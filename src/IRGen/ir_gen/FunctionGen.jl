module FunctionGen

using ..TypeUtils
using ..StructGen # for get_struct_type_string
# One spelling-to-key lookup for signatures and struct bodies (TypeUtils, and the
# package root, which the Builder reads too).
import ..._scope_suffixes, ..._outside_template_args, ...C_LONG_DOUBLE_MLIR, ...host_record_abi
import ..TypeUtils: _fuzzy_struct_lookup, record_memo, note_record_cut
# The compiler's own spelling of a declared constructor (`value_temporary`).
import ...Compiler

export generate_function_thunks

# `offset`, `byte_size` and `bit_size` arrive as hex strings or integers.
_parse_num(x) = StructGen._parse_num(x)

# How a by-value record crosses under x86-64 SysV, from its DWARF facts:
# `sysv_record_abi`, the `sysv_args`/`sysv_ret` statements this generator puts
# on a call, and `sysv_trap_reason`.
include("SysVRecordABI.jl")
include("AAPCS64RecordABI.jl")
include("TextKeys.jl")


"""
    by_value_crossing(c_type, structs, record_abi) -> (kind, key)

How a parameter or return of C type `c_type` crosses a Tier-2 thunk. `kind`:

  * `:direct`   — no record decision to make: a scalar, pointer, reference,
                  function pointer, or STL container (which has its own blob
                  path). `key` is `nothing`.
  * `:enum`     — an enum; `key` is its `__enum__` entry in `structs`, whose
                  `julia_type` is the integer it travels as.
  * `:layout`   — a record with a DWARF member layout; `key` is its entry in
                  `structs`. A template or qualified name (`Box<double>`) is
                  looked up too, not only a bare identifier.
  * `:ignore`   — an empty record clang drops. SysV gives it no class, so
                  it takes no register and no stack slot, and an empty return
                  is `void`.
  * `:regpad`   — an empty record Win64 still passes. `key` is the register
                  type (`i8` for a 1-byte empty class, `i32`/`i64` when
                  alignment widens it). The byte has no state; the thunk
                  passes a zero of that width so later arguments keep their
                  registers. An empty return is still discarded: the thunk
                  stays `void` and the wrapper builds the singleton, but the
                  callee is declared with this return type, which is what
                  clang emitted.
  * `:indirect` — a record C++ passes by invisible reference (non-trivial for
                  the purposes of calls) and that has no layout here. As a
                  parameter the callee takes a pointer, which the thunk passes.
  * `:opaque`   — a record the thunk cannot type: only declared here
                  (constructor homing), a toolchain type left out of
                  `structs` (`std::string_view`), a derived class with no
                  members of its own, or a spelling the scalar map does not
                  know (`long double`).
  * `:conflict` — the table entry for this name stands for several distinct
                  types (see `conflicted_within`): a record whose definitions
                  disagree, an enum whose definitions differ in width, or a
                  record holding either by value. `key` is the conflicted
                  entry, which is the crossing's own or one it holds.
  * `:uncopyable` — a parameter of a class with a destructor, for which no
                  temporary can be made (`value_temporary` says `"none"`): its
                  copy constructor is deleted, private or absent from the
                  library, and no move constructor stands in. Only with
                  `class_raii` (`JLCSIRGenerator._collect_class_raii`), which
                  both generators pass; `key` is the class's entry.

Every `:opaque` crossing used to become `!llvm.ptr`, from `map_cpp_type`'s
fallback or `generate_jlcs_ir`'s bodyless-struct rewrite. A 16-byte
`string_view` then went in as one pointer, an empty `Tag` shifted every later
argument by one register, and a `Box<double>` return was read from RAX while
the callee wrote XMM0. None of these crashed reliably; most returned a
plausible wrong value. `GeneratorCpp` asks this same function, so a function
the thunk cannot call is emitted as a trap on the Julia side, not as a call.
"""
function by_value_crossing(c_type::AbstractString, structs, record_abi;
                           abi::Symbol = host_record_abi(), ret::Bool = false,
                           class_raii = nothing)
    t = _strip_top_cv(c_type)
    kind, key = _table_entry(t, structs)
    kind === :direct && return (:direct, nothing)
    if kind === :enum
        return _conflicted_entry(key, structs) ? (:conflict, key) : (:enum, key)
    elseif kind === :layout
        # A parameter of a class whose temporary cannot be made (see
        # `value_temporary`). A return needs none: it is built in place.
        uncopyable = !ret && class_raii !== nothing &&
                     get(get(class_raii, key, _NO_LIFETIME), :temp, "") == "none"
        # An empty record has an entry too since every defined library record
        # has one (2026-11-14), and its layout is one byte nothing reads: the
        # convention's answer for an empty record (dropped, a register pad,
        # by reference) comes first, as it did while the entry was missing.
        # Only `record_abi`'s `empty` says so; a memberless derived record
        # (`P3 : Pair {}`) has bytes, and is laid out from its bases.
        verdict = _record_facts_verdict(t, record_abi, abi, ret; empty_only = true)
        if verdict !== nothing
            verdict[1] === :conflict && return (:conflict, key)
            return uncopyable ? (:uncopyable, key) : verdict
        end
        held = conflicted_within(key, structs)
        held === nothing || return (:conflict, held)
        return uncopyable ? (:uncopyable, key) : (:layout, key)
    end

    verdict = _record_facts_verdict(t, record_abi, abi, ret)
    verdict === nothing || return verdict
    return (:opaque, nothing)
end

# What `record_abi`'s facts say about a by-value `t` with no layout to cross by
# (or, with `empty_only`, only when they say the record is empty): `:indirect`
# for DW_CC_pass_by_reference, `:ignore`/`:regpad` for an empty record by the
# convention, `(:opaque, nothing)` for an empty record a convention passes whole
# and no layout types; `nothing` when the facts decide nothing. Conflicted facts
# decide nothing without a layout, and with one (`empty_only`) they say
# `(:conflict, nothing)`: the caller names the entry.
function _record_facts_verdict(t::AbstractString, record_abi, abi::Symbol, ret::Bool;
                               empty_only::Bool = false)
    suffixes = _scope_suffixes(t)
    for cand in suffixes
        facts = get(record_abi, cand, nothing)
        facts === nothing && continue
        if get(facts, "conflict", false) == true
            empty_only && return (:conflict, nothing)
            continue
        end
        empty_only && get(facts, "empty", false) != true && return nothing
        pass = get(facts, "pass", nothing)
        pass == "reference" && return (:indirect, nothing)
        if get(facts, "empty", false) == true
            bs = try _parse_byte_size(string(get(facts, "byte_size", "1"))) catch; 1 end
            # C++ says pass-by-value; a C record carries no convention, and
            # there only the GNU size-0 empty struct is empty.
            drops = pass == "value" || (pass === nothing && bs == 0)
            if drops
                # SysV: clang drops the argument and makes an empty return
                # void, even though sizeof is 1. Win64 does not. Measured
                # with clang 22 for x86_64-w64-windows-gnu:
                #   struct Unit {};
                #   int unit_scaled(Unit, int, Unit, int);   // (i8, i32, i8, i32)
                #   Unit unit_make(int);                     // i8 (i32)
                #   struct A8 {} __attribute__((aligned(8)));
                #   int f(A8, int);                          // (i64, i32)
                # Dropping the i8 shifts every later argument: unit_scaled
                # returned garbage instead of `x * 10 + y`. A width that is
                # not 1/2/4/8 is not a Win64 register aggregate, so it is not
                # this case and must not be dropped either.
                if abi === :win64 && pass == "value" && bs in (1, 2, 4, 8)
                    return (:regpad, "i$(bs * 8)")
                end
                # AAPCS64 (Linux): clang passes a C++ empty record as one
                # `i64` and returns it as void. Measured with clang 23 for
                # aarch64-linux-gnu:
                #   struct E0 {};
                #   void arg_E0(E0);      // (i64)
                #   E0 ret_E0(void);      // void
                # (Apple's arm64 PCS drops the argument too; not this.)
                if abi === :aapcs64 && pass == "value" && !ret && bs > 0
                    return (:regpad, "i64")
                end
                if abi !== :win64 || bs == 0 || pass === nothing
                    return (:ignore, nothing)
                end
                return empty_only ? nothing : (:opaque, nothing)
            end
        end
        break
    end
    return nothing
end

_strip_top_cv(c_type) = String(replace(replace(strip(String(c_type)), r"^(?:(?:const|volatile)\s+)+" => ""),
                                       r"(?:\s+(?:const|volatile))+$" => ""))


# The table entry a by-value `t` (top-level cv removed) is laid out from:
# `(:direct, nothing)` for what needs none (a scalar, pointer, reference,
# function pointer or STL container), `(:enum, key)`, `(:layout, key)`, or
# `(:missing, nothing)` for a record with no entry. `by_value_crossing` and
# `conflicted_within` both look types up here, so a member resolves as a
# parameter of its type would.
_table_entry(t::AbstractString, structs)::Tuple{Symbol,Union{Nothing,String}} =
    record_memo(() -> _find_table_entry(t, structs), structs, :entry, String(t))

function _find_table_entry(t::AbstractString, structs)
    (isempty(t) || t in ("void", "unknown")) && return (:direct, nothing)
    (occursin(r"[*&(\[]", _outside_template_args(t)) || startswith(t, "function_ptr")) && return (:direct, nothing)

    mapped = map_cpp_type(t, structs)
    named = startswith(mapped, "!llvm.struct<\"") && endswith(mapped, "\">")
    # A scalar the map knows: `i32`, `f64`, `i1`, …; not `long double`'s
    # (`C_LONG_DOUBLE_MLIR`), which the map knows for a record member and no
    # Julia value can hold (`long double` by itself stays `:opaque`, and both
    # generators trap it).
    (!named && mapped != "!llvm.ptr" && mapped != "" && mapped != C_LONG_DOUBLE_MLIR) && return (:direct, nothing)
    # STL containers keep their own paths (pointer in, byte blob out).
    get_stl_container_size(t) > 0 && return (:direct, nothing)

    # The tables are keyed on the bare DWARF name (`JoinType`, `Box<double>`);
    # a signature inferred from the demangler spells it qualified
    # (`Clipper2Lib::JoinType`). Longest suffix first, as `_has_receiver` does.
    for cand in _scope_suffixes(t)
        haskey(structs, "__enum__" * cand) && return (:enum, "__enum__" * cand)
        key = _fuzzy_struct_lookup(cand, structs)
        key !== nothing && return (:layout, key)
    end
    return (:missing, nothing)
end

"""
    _conflicted_entry(key, structs) -> Bool

Whether the table entry `key` stands for several types a by-value crossing
would tell apart. `parse_dwarf_dump` keys types by their bare DWARF name and
keeps one definition per name; when the definitions disagree it marks the kept
one `"conflict"` and records every definition's size in `"conflict_sizes"`.

A conflicted record has more than one layout, and the one kept need not be the
one a given function means. An enum crosses as an integer of its width, so a
conflicted enum is wrong only when its definitions differ in width: five
4-byte `Type`s with different enumerators (box2d) cross as one `i32`. An enum
whose metadata predates `"conflict_sizes"` is treated as differing.
"""
function _conflicted_entry(key, structs)::Bool
    info = get(structs, key, nothing)
    info isa AbstractDict || return false
    get(info, "conflict", false) == true || return false
    startswith(String(key), "__enum__") || return true
    sizes = get(info, "conflict_sizes", nothing)
    return sizes === nothing || length(unique(sizes)) > 1
end

"""
    conflicted_within(key, structs) -> Union{String,Nothing}

The conflicted entry (`_conflicted_entry`) that passing the record or enum
`key` by value would lay out: `key` itself, or one it holds by value at any
depth, through a base or a placed member, arrays included. `nothing` when
there is none. A pointer, reference, function pointer or STL container member
holds nothing by value, and a static or other unplaced member is not part of
the object.

Types are keyed by bare name, so a record holding a conflicted one by value
crosses with the kept definition's layout inside it, as wrong as passing that
definition directly. llama.cpp's `graph` and `extra_buffer_type` even name
themselves as their base; `seen` stops the walk there.
"""
conflicted_within(key, structs)::Union{String,Nothing} =
    record_memo(() -> conflicted_within(key, structs, Set{String}()), structs, :conflict, String(key))

function conflicted_within(key, structs, seen::Set{String})
    key = String(key)
    _conflicted_entry(key, structs) && return key
    (startswith(key, "__enum__") || key in seen) && return nothing
    push!(seen, key)
    info = get(structs, key, nothing)
    info isa AbstractDict || return nothing
    for b in get(info, "base_classes", [])
        hit = _held_conflict(replace(String(get(b, "type", "")), r"^(?:class|struct)\s+" => ""), structs, seen)
        hit === nothing || return hit
    end
    for m in get(info, "members", [])
        (get(m, "offset", nothing) === nothing && !haskey(m, "data_bit_offset")) && continue
        hit = _held_conflict(String(get(m, "c_type", "")), structs, seen)
        hit === nothing || return hit
    end
    return nothing
end

# What a base or member of C type `c_type` holds by value; see `conflicted_within`.
function _held_conflict(c_type::AbstractString, structs, seen::Set{String})
    t = _strip_top_cv(replace(_strip_top_cv(c_type), r"(?:\[\d*\])+$" => ""))
    kind, key = _table_entry(t, structs)
    kind in (:enum, :layout) || return nothing
    return conflicted_within(key, structs, seen)
end

"""
    conflict_crossings(func, structs) -> Vector{String}

One phrase per parameter or return of `func` whose by-value crossing is
`:conflict` (`by_value_crossing`), in signature order; empty when none is. The
thunk generator's reasons (`thunk_crossings`) and both Julia generators' trap
stubs say it this way.
"""
function conflict_crossings(func, structs)::Vector{String}
    out = String[]
    for p in get(func, "parameters", [])
        ct = String(get(p, "c_type", ""))
        kind, key = by_value_crossing(ct, structs, Dict{String,Any}())
        kind === :conflict && push!(out, "takes `$ct` by value" * _conflict_detail(ct, key, structs))
    end
    ret_c = String(get(get(func, "return_type", Dict()), "c_type", "void"))
    kind, key = by_value_crossing(ret_c, structs, Dict{String,Any}())
    kind === :conflict && push!(out, "returns `$ret_c` by value" * _conflict_detail(ret_c, key, structs))
    return out
end

# ", which holds `impl` by value, and distinct records in this library are
# named `impl` (8 and 24 bytes)": the rest of a `conflict_crossings` phrase for
# the crossing of `c_type` whose conflicted entry is `key`.
function _conflict_detail(c_type::AbstractString, key::AbstractString, structs)::String
    is_enum = startswith(key, "__enum__")
    name = is_enum ? key[length("__enum__")+1:end] : String(key)
    own = _table_entry(_strip_top_cv(c_type), structs)[2]
    held = own == key ? "" : ", which holds `$name` by value"
    sizes = get(get(structs, key, Dict()), "conflict_sizes", nothing)
    if is_enum
        sizes === nothing &&
            return "$held, and distinct enums in this library are named `$name`; this metadata " *
                   "does not record their widths (rebuild to record them)"
        return "$held, and enums of different widths in this library are named `$name` ($(_bytes_phrase(sizes)))"
    end
    what = "$held, and distinct records in this library are named `$name`"
    (sizes === nothing || isempty(sizes)) && return what
    return "$what ($(length(unique(sizes)) == 1 ? "all " : "")$(_bytes_phrase(sizes)))"
end

function _bytes_phrase(sizes)::String
    s = string.(sort(unique(Int.(sizes))))
    return (length(s) == 1 ? s[1] : join(s[1:end-1], ", ") * " and " * s[end]) * " bytes"
end

"""
    record_passes_by_reference(c_type, key, record_abi) -> Bool

Whether DWARF says the record `c_type` names (table key `key`, when it has a
layout) is non-trivial for the purposes of calls: `DW_CC_pass_by_reference`. The
Itanium ABI then passes it as a pointer to a caller-owned temporary and returns
it through a hidden sret pointer, whatever its size — a 4-byte class with a
destructor is not returned in EAX. `false` when the facts are absent (metadata
from before `record_abi`, or a C record), which keeps the size-based path.
"""
function record_passes_by_reference(c_type::AbstractString, key, record_abi)::Bool
    t = strip(String(c_type))
    t = replace(t, r"^(?:(?:const|volatile)\s+)+" => "")
    t = String(replace(t, r"(?:\s+(?:const|volatile))+$" => ""))
    cands = key === nothing ? _scope_suffixes(t) : vcat(String(key), _scope_suffixes(t))
    for cand in cands
        facts = get(record_abi, cand, nothing)
        facts === nothing && continue
        get(facts, "conflict", false) == true && return false
        return get(facts, "pass", nothing) == "reference"
    end
    return false
end

const _NO_LIFETIME = Dict{Symbol,String}()

"""
    value_temporary(entry, key, structs, record_abi, unemitted; demangle) -> (how, ctor, why)

How the temporary of a by-value parameter of class `key` is made, for a class
with a destructor in the library (`entry`, its row of
`JLCSIRGenerator._collect_class_raii`). C++ passes such a class as a pointer
to a temporary the caller makes and destroys, so the thunk has to make one:

  * `"copy"` — the copy constructor `ctor`, which the library defines and a
    caller may use.
  * `"move"` — the move constructor `ctor`, when C++ itself has no copy to
    make (the copy constructor is deleted, not public, or implicitly deleted
    by a declared move) and the library defines a move constructor a caller
    may use. The argument's storage is left moved-from.
  * `"bits"` — the bytes, only where the copy is trivial: the class declares
    no copy or move constructor and holds nothing with a copy of its own
    (`_bitwise_copyable`), or it declares a copy constructor the forced unit
    was asked to define and had nothing to emit for (`unemitted`:
    `X(const X&) = default` over such members), or, its copy deleted, a move
    constructor of that kind. The same where the copy or move is the forced
    unit's whole call of such a constructor (`_trivial_whole_call`); on a
    class that does not copy as its bytes that function is the `"copy"`.
  * `"none"` — no temporary can be made, and `why` says so. The function is
    an ABI trap on both sides (`by_value_crossing` says `:uncopyable`),
    unless the build compiled the type's own copy, move and end
    (`JLCSIRGenerator._caller_temporary`): the class is then `"caller"`, and
    the wrapper makes the temporary with them and passes its address.

Decided from the declarations DWARF records (`record_abi[key]["constructors"]`:
`deleted`, `accessibility`), never from a symbol's absence. The thunk used to
read "no copy-constructor symbol" as "the copy is trivial" and copy the bytes;
a deleted copy constructor has no symbol either, so a move-only class was
duplicated and one of the two destroyed (`consume(Uniq)` freed the caller's
object, 2026-11-17). A copy C++ would make and the library cannot (an inline
or implicit one nothing emitted) is `"none"`, not a move: a caller who passes
a copyable object does not expect to lose it. Metadata from before the
declarations were recorded cannot say which case it is, and says to rebuild.
"""
function value_temporary(entry::AbstractDict, key::AbstractString, structs, record_abi, unemitted;
                         demangle = Compiler._demangle)
    name = String(key)
    cant(why) = ("none", "", why)
    haskey(entry, :ambiguous) &&
        return cant("distinct classes in this library are named `$name` ($(entry[:ambiguous])), " *
                    "and its temporary needs the constructor and destructor of the one meant")
    info = get(structs, name, nothing)
    scopes = info isa AbstractDict ? get(info, "scopes", ()) : ()
    length(scopes) > 1 &&
        return cant("distinct types in this library are named `$name` (in " *
                    join(("`$(isempty(s) ? "::" : s)`" for s in scopes), ", ") *
                    "), and its temporary needs the constructor and destructor of the one meant")
    # The library has no destructor that ends a temporary where it stands
    # (`JLCSIRGenerator._choose_destructor!`). And whatever chose `:dtor`, the
    # deleting destructor is never a scope's: it frees the thunk's frame.
    haskey(entry, :no_dtor) && return cant(String(entry[:no_dtor]))
    occursin(r"D0(?:B[A-Za-z0-9_]+?)?Ev$", String(get(entry, :dtor, ""))) &&
        return cant("the library defines only its deleting destructor, which frees the object " *
                    "and cannot end a temporary")

    facts = get(record_abi, name, nothing)
    facts isa AbstractDict || (facts = _NO_FACTS)
    rows = get(facts, "constructors", nothing)
    recorded = haskey(facts, "constructors") || haskey(facts, "methods")
    (copy_row, move_row, unread) = rows isa AbstractVector ? _copy_move_declarations(rows, demangle) :
                                   (nothing, nothing, false)
    copy_sym = String(get(entry, :copy_ctor, ""))
    move_sym = String(get(entry, :move_ctor, ""))
    # A constructor the library defines names its own declaration: the row
    # whose unified `C4` key it is a variant of.
    row_of(sym, known) = (isempty(sym) || !(rows isa AbstractVector)) ? known :
        something(_first_row(r -> sym in Compiler._constructor_variants(String(get(r, "symbol", ""))), rows),
                  Some(known))
    copy_row = row_of(copy_sym, copy_row)
    move_row = row_of(move_sym, move_row)
    access(r) = String(get(r, "accessibility", "public"))
    open_to_callers(r) = get(r, "deleted", false) != true && access(r) == "public"

    if !isempty(copy_sym) && (copy_row === nothing || open_to_callers(copy_row))
        _trivial_whole_call(entry, :copy_ctor_of, name, structs, record_abi, unemitted) && return ("bits", "", "")
        return ("copy", copy_sym, "")
    end
    # `no_copy`: C++ has no copy for a caller to make, so it moves. Anything
    # else that keeps the copy from being made here is `cant`.
    no_copy = if copy_row !== nothing
        if get(copy_row, "deleted", false) == true
            "its copy constructor is deleted"
        elseif access(copy_row) != "public"
            "its copy constructor is $(access(copy_row))"
        elseif String(get(copy_row, "symbol", "")) in unemitted && _bitwise_copyable(name, structs, record_abi)
            return ("bits", "", "")
        else
            return cant("the library does not define its copy constructor")
        end
    elseif !recorded
        # A toolchain record's declarations are never recorded; a library
        # record's are by any build since they were (2026-11-15).
        info isa AbstractDict && get(info, "toolchain", false) == true &&
            return cant("it is declared in a toolchain header, and the metadata does not record " *
                        "which constructors such a class declares")
        return cant("this metadata does not say which constructors it declares " *
                    "(rebuild the library to record them)")
    elseif unread
        return cant("one of its constructors could not be read from its symbol, " *
                    "so whether it can be copied is not known")
    elseif move_row !== nothing
        "it declares a move constructor and no copy constructor"
    elseif _declares_move_assignment(facts)
        "it declares a move assignment operator and no copy constructor"
    elseif _bitwise_copyable(name, structs, record_abi)
        return ("bits", "", "")
    else
        return cant("its copy constructor is implicit and not trivial, and the library has no definition of it")
    end
    if !isempty(move_sym) && (move_row === nothing || open_to_callers(move_row))
        _trivial_whole_call(entry, :move_ctor_of, name, structs, record_abi, unemitted) && return ("bits", "", "")
        return ("move", move_sym, "")
    end
    # A declared move the forced unit had nothing to emit for is trivial: C++
    # moves such an object by its bytes too.
    if move_row !== nothing && open_to_callers(move_row) &&
       String(get(move_row, "symbol", "")) in unemitted && _bitwise_copyable(name, structs, record_abi)
        return ("bits", "", "")
    end
    no_move = move_row === nothing ? "it has no move constructor" :
              get(move_row, "deleted", false) == true ? "its move constructor is deleted" :
              access(move_row) != "public" ? "its move constructor is $(access(move_row))" :
              "the library does not define its move constructor"
    return cant("$no_copy and $no_move")
end

const _NO_FACTS = Dict{String,Any}()

# Whether the copy (`:copy_ctor_of`) or move (`:move_ctor_of`) constructor
# `entry` names is the forced unit's whole call of a constructor it had
# nothing to emit for (`Compiler._inlined_constructor_rows`; the function row
# carries `default_arguments.inlined`, `_collect_class_raii` the constructor it
# stands for), on a class that copies as its bytes: then C++'s copy is the
# bytes, as it was before such functions existed (`X(const X&) = default`).
# On a class that does not, the function is the copy (an `always_inline` one).
function _trivial_whole_call(entry, slot::Symbol, name, structs, record_abi, unemitted)::Bool
    of = String(get(entry, slot, ""))
    return !isempty(of) && of in unemitted && _bitwise_copyable(name, structs, record_abi)
end

"""
    _temporary_align(key, structs) -> Int

The alignment of a by-value temporary of the record `key`: what `operator new`
gives any object (16), or the record's own where DWARF says more
(`_sysv_record_align`: `alignas(32)`, a wide vector member). The temporary is
an `alloca` of bytes, whose alignment is 1 unless stated, and a constructor
that stores a 16-byte vector with an aligned move faults on anything less.
"""
function _temporary_align(key, structs)::Int
    own = try
        _sysv_record_align(String(key), structs)
    catch
        nothing
    end
    return max(16, own isa Integer ? Int(own) : 1)
end

function _first_row(pred, rows)
    for r in rows
        r isa AbstractDict && pred(r) && return r
    end
    return nothing
end

"""
    _copy_move_declarations(rows, demangle) -> (copy_row, move_row, unread)

Of a record's declared constructors (`record_abi[key]["constructors"]`), the
copy constructor's row and the move constructor's, each `nothing` when the
class declares none. A row says only its unified `C4` symbol, so the
parameters are read from the demangled name, the compiler's own spelling
(`Compiler._constructor_spelling`): one parameter, a reference to the class
itself. `unread` when a constructor that takes one reference could not be
spelled (an ABI tag, an anonymous namespace), so the caller cannot say the
class declares neither.
"""
function _copy_move_declarations(rows, demangle)
    copy_row = nothing
    move_row = nothing
    unread = false
    for r in rows
        r isa AbstractDict || continue
        sym = String(get(r, "symbol", ""))
        # Only a constructor whose parameter list opens with a reference (`R`,
        # or `O` for `&&`) can be either, and a constructor template is neither.
        (occursin(r"C4[^E]*E[RO]", sym) && !occursin("C4I", sym)) || continue
        dm = demangle(sym)
        spelled = dm === nothing ? nothing : Compiler._constructor_spelling(dm)
        if spelled === nothing
            unread = true
            continue
        end
        (cls, params) = spelled
        length(params) == 1 || continue
        p = params[1]
        base = strip(replace(rstrip(p, '&'), r"\b(?:const|volatile)\b" => ""))
        base == cls || continue
        endswith(p, "&&") ? (move_row = r) : (copy_row = r)
    end
    return (copy_row, move_row, unread)
end

# `X& operator=(X&&)` among a record's declared member functions (`aS` is
# `operator=`, `O` an rvalue reference): declaring one deletes the implicit
# copy constructor. Any `operator=` taking an rvalue reference counts, which
# errs toward refusing the copy.
_declares_move_assignment(facts) =
    any(m -> m isa AbstractDict && occursin("aSEO", String(get(m, "symbol", ""))), get(facts, "methods", ()))

"""
    _bitwise_copyable(key, structs, record_abi) -> Bool

Whether an implicit or defaulted copy of the record `key` is its bytes: no
virtual function or base (the copy would set the vptr), and every base and
every member it holds by value is a scalar, a pointer, an enum, or a record
DWARF says is trivial for the purposes of calls (`pass` is `"value"`). A
member whose type has no facts is not known to be, and answers `false`.
"""
function _bitwise_copyable(key::AbstractString, structs, record_abi)::Bool
    info = get(structs, key, nothing)
    info isa AbstractDict || return false
    facts = get(record_abi, key, nothing)
    facts isa AbstractDict &&
        any(m -> m isa AbstractDict && get(m, "virtual", false) == true, get(facts, "methods", ())) && return false
    for b in get(info, "base_classes", [])
        get(b, "virtual", false) == true && return false
        _held_bitwise(replace(String(get(b, "type", "")), r"^(?:class|struct)\s+" => ""), structs, record_abi) || return false
    end
    for m in get(info, "members", [])
        startswith(String(get(m, "name", "")), "_vptr") && return false
        (get(m, "offset", nothing) === nothing && !haskey(m, "data_bit_offset")) && continue   # a static member
        _held_bitwise(String(get(m, "c_type", "")), structs, record_abi) || return false
    end
    return true
end

"""
    _has_virtual_base(key, structs) -> Bool

Whether the record `key` has a virtual base, its own or one a base brings:
its base-object constructor and destructor (`C2`, `D2`) then take a VTT.
"""
function _has_virtual_base(key::AbstractString, structs, seen::Set{String} = Set{String}())::Bool
    k = String(key)
    k in seen && return false
    push!(seen, k)
    info = get(structs, k, nothing)
    info isa AbstractDict || return false
    for b in get(info, "base_classes", [])
        get(b, "virtual", false) == true && return true
        t = _strip_top_cv(replace(String(get(b, "type", "")), r"^(?:class|struct)\s+" => ""))
        (kind, base) = _table_entry(t, structs)
        kind === :layout && _has_virtual_base(base, structs, seen) && return true
    end
    return false
end

# Whether a base or member of C type `c_type` copies as its bytes; see `_bitwise_copyable`.
function _held_bitwise(c_type::AbstractString, structs, record_abi)::Bool
    t = _strip_top_cv(replace(_strip_top_cv(c_type), r"(?:\[\d*\])+$" => ""))
    (isempty(t) || t in ("void", "unknown")) && return false
    (occursin(r"[*&(]", _outside_template_args(t)) || startswith(t, "function_ptr")) && return true
    for cand in _scope_suffixes(t)
        facts = get(record_abi, cand, nothing)
        facts isa AbstractDict || continue
        return get(facts, "conflict", false) != true && get(facts, "pass", nothing) == "value"
    end
    kind, _ = _table_entry(t, structs)
    return kind === :enum || (kind === :direct && get_stl_container_size(t) == 0)
end

"""
    returns_in_caller_buffer(func, structs, record_abi; abi) -> Bool

Whether `func`'s thunk constructs its return in a buffer the CALLER supplies:
a record DWARF says is non-trivial for the purposes of calls
(`record_passes_by_reference`), with a layout (`by_value_crossing` says
`:layout`) or an STL container returned by value (its own `:direct` path:
`std::string`, `std::map`), or a `std::function` returned by value
(`returned_std_function_bytes`: `:indirect`, with a size). Such an
object is built where the caller asked and is never moved; the thunk returns
void, its first argument slot holds the buffer's address, and its name is
`thunk_symbol(mangled, true)`. The thunk generator and every call site (the
generated wrapper) ask this one function, so the two always agree.

Before 2026-11-13 the thunk built the object in its own `alloca` and returned
the bytes, which MLIR's C-interface wrapper copied into the caller's buffer: a
bytewise move of an object C++ says may not be moved that way. It held only for
records with no pointer into themselves; libstdc++'s short `std::string` came
back pointing at the thunk's dead frame.
"""
function returns_in_caller_buffer(func, structs, record_abi; abi::Symbol = host_record_abi())::Bool
    ret_c = String(get(get(func, "return_type", Dict()), "c_type", "void"))
    (k, key) = by_value_crossing(ret_c, structs, record_abi; abi, ret = true)
    return _returns_in_caller_buffer(ret_c, k, key, record_abi)
end
_returns_in_caller_buffer(ret_c, kind, key, record_abi) =
    (kind === :layout && record_passes_by_reference(ret_c, key, record_abi)) ||
    (kind === :direct && _stl_by_value(ret_c) && record_passes_by_reference(ret_c, nothing, record_abi)) ||
    (kind === :indirect && returned_std_function_bytes(ret_c, record_abi) > 0)

"""
    returned_std_function_bytes(c_type, record_abi) -> Int

The size of the caller's buffer a `std::function` returned by value is built
in, or 0 for any other return. Such a type has no layout here and C++ returns
it through a hidden pointer (`by_value_crossing` says `:indirect`), which the
thunk passes when the DWARF gave the type a size: the buffer is the caller's
(`returns_in_caller_buffer`), exactly as for a standard container. The object
is then held and ended by what the build's compiler said about the type
(`owned_key`, the metadata's `ownership`), never read.

Only a `std::function` by name (`std_function_key`), and since 2026-12-23 a
`variant<…>`, which a wrapper reads in that buffer (`CxxContainers.take!`) and ends:
every other record that is `:indirect` in a return keeps its refusal.
"""
function returned_std_function_bytes(c_type::AbstractString, record_abi)::Int
    t = _strip_top_cv(String(c_type))
    (std_function_key(t) == t || any(c -> startswith(c, "variant<"), _scope_suffixes(t))) || return 0
    for cand in _scope_suffixes(t)
        facts = get(record_abi, cand, nothing)
        facts isa AbstractDict || continue
        get(facts, "conflict", false) == true && return 0
        get(facts, "pass", nothing) == "reference" || return 0
        n = _parse_num(get(facts, "byte_size", nothing))
        return (n === nothing || n <= 0) ? 0 : Int(n)
    end
    return 0
end

# The DWARF byte size `record_abi` holds for the record `c_type` names, looked up
# as `record_passes_by_reference` looks it up: the size of an STL container's
# hidden return slot, which has no table entry of its own (libstdc++'s string
# is 32 bytes, libc++'s 24, so never a table of sizes).
function _record_abi_bytes(c_type::AbstractString, record_abi)
    t = _strip_top_cv(String(c_type))
    for cand in _scope_suffixes(t)
        facts = get(record_abi, cand, nothing)
        facts === nothing && continue
        n = _parse_num(get(facts, "byte_size", nothing))
        n === nothing || return n
    end
    error("no byte size in record_abi for `$c_type`, which returns_in_caller_buffer said is passed by reference")
end

"""
    stl_value_bytes(c_type, record_abi) -> Int

The byte size of the STL container `c_type` where one crosses BY VALUE (a
return's buffer, the bytes a wrapper holds, a by-value parameter's copy): the
size the DWARF gave this instantiation (`record_abi`), else the table's
(`get_stl_container_size`), and 0 for what is not a container.

The table knows a template by its name, and one name has several sizes:
`std::vector<bool>` is 40 bytes in libstdc++ where every other `std::vector`
is 24, and libc++'s containers are not libstdc++'s. Sized by the table alone,
a `vector<bool>` return got a 24-byte buffer the callee built a 40-byte
object in (2026-11-23, the type matrix). Every place that sizes a container
value asks this, so the wrapper's buffer and the thunk's agree.
"""
function stl_value_bytes(c_type::AbstractString, record_abi)::Int
    t = _strip_top_cv(String(c_type))
    table = get_stl_container_size(t)
    table > 0 || return 0
    for cand in _scope_suffixes(t)
        facts = get(record_abi, cand, nothing)
        facts === nothing && continue
        get(facts, "conflict", false) == true && continue
        n = _parse_num(get(facts, "byte_size", nothing))
        (n !== nothing && n > 0) && return n
    end
    return table
end

"""
    owned_key(c_type, structs, record_abi; abi, ret) -> Union{Nothing,String}

The name ownership facts are filed under (the metadata's `ownership`) for the
record a by-value `c_type` names, when it is one C++ will not copy bytewise
(DWARF's `DW_CC_pass_by_reference`: a destructor, a copy or move constructor
of its own, or a member with one). `nothing` for everything else: a scalar, a
pointer or reference, an enum, a record C++ passes in registers or as bytes.

Three shapes have a key:

  * a record with a layout here → its key in `structs`;
  * a standard container by value (`std::vector<int>`, `std::map<…>`), which
    has no layout of its own here → its spelling, top-level cv cut;
  * a record with no layout here that passes by reference (`:indirect`:
    `std::function<int (int)>`, a class only declared) → its spelling.

Such an object is built where it will live and may point into itself, own
memory, or both. Whether it must be ENDED and whether it can be COPIED are the
compiler's answers, which the build asks for per key (`OwnershipUnit`); the
build and both generator paths ask this one function which types those are,
so a fact is looked up under the key it was filed under.
"""
function owned_key(c_type::AbstractString, structs, record_abi;
                   abi::Symbol = host_record_abi(), ret::Bool = false)
    t = _strip_top_cv(String(c_type))
    (isempty(t) || t == "void") && return nothing
    occursin(r"[*&(\[]", _outside_template_args(t)) && return nothing
    (kind, key) = by_value_crossing(t, structs, record_abi; abi, ret)
    if kind === :layout
        return record_passes_by_reference(t, key, record_abi) ? String(key) : nothing
    elseif kind === :direct
        return (_stl_by_value(t) && record_passes_by_reference(t, nothing, record_abi)) ? t : nothing
    elseif kind === :indirect
        return t
    end
    return nothing
end

"""
    string_param_key(c_type, record_abi) -> Union{Nothing,String}

The `record_abi` key of the `std::basic_string` a parameter of C type `c_type`
takes by `const&` or by value: the two positions where a wrapper builds one
from a Julia string (`StdStrings.string_arg`). `nothing` for anything else: a
pointer, a non-`const` reference (an out-parameter the library writes to), an
rvalue reference, any other type. The build asks it which strings need a
function that builds one (`OwnershipUnit.string_keys`), and GeneratorCpp which
parameters it builds (`_string_param_plan`), so the two agree on the positions.
"""
function string_param_key(c_type::AbstractString, record_abi)
    t = strip(String(c_type))
    occursin(r"[*(\[]", _outside_template_args(t)) && return nothing
    byref = endswith(t, "&")
    byref && endswith(t, "&&") && return nothing
    core = byref ? strip(t[1:prevind(t, end)]) : t
    # Only `const T&` builds a temporary; `T&` is written to by the callee.
    is_const = occursin(r"^const\s", core) || occursin(r"\sconst$", core)
    byref && !is_const && return nothing
    core = _strip_top_cv(core)
    for cand in _scope_suffixes(core)
        (startswith(cand, "basic_string<") && haskey(record_abi, cand)) && return cand
    end
    return nothing
end

# A constructor from characters and a count, `T(const char*, size_t)`, by its
# linkage name: any variant, ABI tags allowed, `size_t` as `unsigned long`
# (LP64), `unsigned long long` (LLP64) or `unsigned int`.
const _TEXT_VIEW_CTOR = r"C[1-4](?:B\d+[A-Za-z0-9_]+)*EPKc[mjy]$"
const _TEXT_VIEW_DATA = r"4data(?:B\d+[A-Za-z0-9_]+)*Ev$"
const _TEXT_VIEW_SIZE = r"4size(?:B\d+[A-Za-z0-9_]+)*Ev$"

# Whether the record's own declarations (`record_abi`'s `constructors` and
# `methods` rows) look like a view of characters: a public constructor from a
# `const char*` and a count, and public `data()` and `size()`.
function _declares_text_view(entry)
    entry isa AbstractDict || return false
    usable(r) = r isa AbstractDict && get(r, "accessibility", "public") == "public" && get(r, "deleted", false) != true
    named(r, re) = usable(r) && occursin(re, String(get(r, "symbol", "")))
    any(r -> named(r, _TEXT_VIEW_CTOR), get(entry, "constructors", Any[])) || return false
    methods = get(entry, "methods", Any[])
    return any(r -> named(r, _TEXT_VIEW_DATA), methods) && any(r -> named(r, _TEXT_VIEW_SIZE), methods)
end

_is_char_string_view_name(name::AbstractString) =
    startswith(name, "basic_string_view<char,") || startswith(name, "basic_string_view<char>")

"""
    text_view_key(c_type, structs, record_abi) -> Union{Nothing,String}

The name a parameter of C type `c_type` is filed under in the metadata's
`ownership` (its `views`) where it MAY be a view of characters: a type taken
by value or by `const&`, the two positions where a wrapper builds one from a
Julia string for the length of the call. `nothing` for anything else: a
pointer, a non-`const` reference, an rvalue reference, a `std::basic_string`
(which owns its characters and has rules of its own, `string_param_key`).

This only NOMINATES, from what the metadata has:

  * a `basic_string_view<char, …>` by name (the standard one has no member
    rows here: it is a toolchain record), filed under its key in `record_abi`
    or `structs` where one is there, else under its bare spelling;
  * a record whose own declarations look like one (`_declares_text_view`:
    fmt's `basic_string_view`, any library's own).

Whether the type IS such a view is the build's compiler's answer
(`OwnershipUnit.VIEW_PREAMBLE`: built from `(const char*, size_t)`, read back
by `data()` and `size()`, trivially copyable and destructible), so a caller
acts on the `views` entry filed under this key, never on the key alone. The
build asks it which types to put to the compiler and GeneratorCpp which
parameters take a string (`_view_param_plan`), so the two agree on the
positions.
"""
function text_view_key(c_type::AbstractString, structs, record_abi)
    t = strip(String(c_type))
    occursin(r"[*(\[]", _outside_template_args(t)) && return nothing
    byref = endswith(t, "&")
    byref && endswith(t, "&&") && return nothing
    core = byref ? strip(t[1:prevind(t, end)]) : t
    is_const = occursin(r"^const\s", core) || occursin(r"\sconst$", core)
    byref && !is_const && return nothing
    core = _strip_top_cv(core)
    isempty(core) && return nothing
    bare = nothing
    for cand in _scope_suffixes(core)
        startswith(cand, "basic_string<") && return nothing
        if _is_char_string_view_name(cand)
            (haskey(record_abi, cand) || haskey(structs, cand)) && return String(cand)
            bare = String(cand)
        elseif _declares_text_view(get(record_abi, cand, nothing))
            return String(cand)
        end
    end
    return bare
end

# A public constructor whose first parameter is a pointer, by its linkage name.
const _POINTER_CTOR = r"C[1-4](?:B\d+[A-Za-z0-9_]+)*EP.+$"

# Whether the record's own declarations look like a view of elements: a public
# constructor from a pointer and something more, and public `data()` and `size()`.
function _declares_element_view(entry)
    entry isa AbstractDict || return false
    named(r, re) = r isa AbstractDict && get(r, "accessibility", "public") == "public" && get(r, "deleted", false) != true &&
                   occursin(re, String(get(r, "symbol", "")))
    methods = get(entry, "methods", Any[])
    return any(r -> named(r, _POINTER_CTOR), get(entry, "constructors", Any[])) &&
           any(r -> named(r, _TEXT_VIEW_DATA), methods) && any(r -> named(r, _TEXT_VIEW_SIZE), methods)
end

# Whether an object of the record `key` holds a pointer, itself or in a member or
# base held by value. One that does not has its elements inside it and is no view of
# anyone's memory. `true` where the layout is not known: the compiler says.
function _holds_pointer(key::AbstractString, structs, depth::Int = 0)::Bool
    def = get(structs, key, nothing)
    (def isa AbstractDict && depth < 6) || return true
    held = String[String(get(m, "c_type", "")) for m in get(def, "members", Any[]) if m isa AbstractDict]
    append!(held, String[String(get(b, "type", get(b, "name", ""))) for b in get(def, "base_classes", Any[]) if b isa AbstractDict])
    for t in held
        occursin(r"\*(?:\s|const|volatile)*$", t) && return true
        t = _strip_top_cv(t)
        k = findfirst(c -> haskey(structs, c), _scope_suffixes(t))
        k === nothing || (_holds_pointer(_scope_suffixes(t)[k], structs, depth + 1) && return true)
    end
    return false
end

"""
    element_view_key(c_type, structs, record_abi) -> Union{Nothing,String}

The name a type is filed under in the metadata's `ownership` (its
`element_views`) where it MAY be a view of elements someone else owns, which a
Julia vector's own memory can be behind: `c_type` names it by value or by one
reference (`array_position` says which). `nothing` for anything else, and for a
view of characters (`text_view_key`), which takes a Julia string.

This only NOMINATES: a `span<…>` by name, or a record whose own declarations look
like one (`_declares_element_view`: abseil's `Span`, a library's own) and that
holds a pointer. Whether the type IS such a view, and of what, is the build's
compiler's answer (`OwnershipUnit.ARRAY_PREAMBLE`: `data()` and `size()`, trivially
copyable and destructible), so a caller acts on the `element_views` entry filed under
this key, never on the key alone. The build asks it which types to put to the
compiler and GeneratorCpp which positions take and return a Julia vector
(`_elem_view_plan`), so the two agree.
"""
function element_view_key(c_type::AbstractString, structs, record_abi)
    t = _strip_top_cv(String(c_type))
    isempty(t) && return nothing
    t = endswith(t, "&&") ? chop(t; tail = 2) : endswith(t, "&") ? chop(t) : t
    t = _strip_top_cv(t)
    (isempty(t) || occursin(r"[*&(\[]", _outside_template_args(t))) && return nothing
    cands = _scope_suffixes(t)
    any(c -> occursin(r"^basic_string(?:_view)?<", c), cands) && return nothing
    for c in cands
        entry = get(record_abi, c, nothing)
        _declares_text_view(entry) && return nothing
        startswith(c, "span<") && return String(c)
        entry === nothing && continue
        return _declares_element_view(entry) && _holds_pointer(c, structs) ? String(c) : nothing
    end
    return nothing
end

"""
    array_key(c_type) -> Union{Nothing,String}

The name a type is filed under in the metadata's `ownership` (its `arrays`)
where it MAY be an array a Julia vector is taken for, and read into: `c_type`
names it by value or by one reference (`&`, `&&`), and the key is its spelling
with that reference and the cv-qualifiers cut, which is what `owned_key`
answers for the same type taken by value. `nothing` for anything else, a
pointer to one included.

This only NOMINATES, by the name: a `vector<…>`. A library may have a
`vector<…>` template of its own, `std::vector<bool>` is no array of `bool`s,
and a vector of what is not plain data is none a Julia vector's memory can be
copied into. Whether the type IS a contiguous array, what its elements are and
whether one can be built from them is the build's compiler's answer
(`OwnershipUnit.ARRAY_PREAMBLE`: `data()` gives a pointer to objects, `size()`
a count, the last level's elements are trivially copyable), so a caller acts
on the `arrays` entry filed under this key, never on the key alone. The build
asks it which types to put to the compiler and GeneratorCpp which positions
take and return a Julia vector (`_array_plan`), so the two agree.
"""
function array_key(c_type::AbstractString)
    t = _strip_top_cv(String(c_type))
    isempty(t) && return nothing
    t = endswith(t, "&&") ? chop(t; tail = 2) : endswith(t, "&") ? chop(t) : t
    t = _strip_top_cv(t)
    (isempty(t) || occursin(r"[*&(\[]", _outside_template_args(t))) && return nothing
    any(c -> startswith(c, "vector<"), _scope_suffixes(t)) || return nothing
    return String(t)
end

"""
    fixed_array_key(c_type) -> Union{Nothing,String}

The name a type is filed under in the metadata's `ownership` (its
`fixed_arrays`) where it MAY be a fixed array, N elements of one type in the
object itself, which a Julia `NTuple{N, T}` is the bytes of: `c_type` names it
by value or by one reference (`&`, `&&`), and the key is its spelling with
that reference and the cv-qualifiers cut. `nothing` for anything else, a
pointer to one included.

This only NOMINATES, by the name: an `array<…>` (`std::array`, or a library's
own template of that name). Whether the type IS such an array, how many
elements and of what, is the build's compiler's answer
(`OwnershipUnit.FIXED_PREAMBLE`: a value made at compile time has its
elements at its own address and says how many, and its bytes are exactly
those elements), so a caller acts on the `fixed_arrays` entry filed under this
key, never on the key alone. The build asks it which types to put to the
compiler and GeneratorCpp which positions take a Julia tuple
(`_fixed_param_plan`), so the two agree.
"""
function fixed_array_key(c_type::AbstractString)
    t = _strip_top_cv(String(c_type))
    isempty(t) && return nothing
    t = endswith(t, "&&") ? chop(t; tail = 2) : endswith(t, "&") ? chop(t) : t
    t = _strip_top_cv(t)
    (isempty(t) || occursin(r"[*&(\[]", _outside_template_args(t))) && return nothing
    any(c -> startswith(c, "array<"), _scope_suffixes(t)) || return nothing
    return String(t)
end

"""
    list_key(c_type) -> Union{Nothing,String}

The name a type is filed under in the metadata's `ownership` (its `lists`)
where it MAY be a list of initial values, which a Julia vector or tuple is
taken for: `c_type` names it by value or by one reference (`&`, `&&`), and the
key is its spelling with that reference and the cv-qualifiers cut. `nothing`
for anything else, a pointer to one included.

This only NOMINATES, by the name: an `initializer_list<…>` (the standard one, or
a library's own template of that name). Whether the type IS such a list, and of
what, is the build's compiler's answer (`OwnershipUnit.LIST_PREAMBLE`), so a
caller acts on the `lists` entry filed under this key, never on the key alone.
The build asks it which types to put to the compiler and GeneratorCpp which
positions take a Julia vector or tuple (`_list_plan`), so the two agree.
"""
function list_key(c_type::AbstractString)
    t = _strip_top_cv(String(c_type))
    isempty(t) && return nothing
    t = endswith(t, "&&") ? chop(t; tail = 2) : endswith(t, "&") ? chop(t) : t
    t = _strip_top_cv(t)
    (isempty(t) || occursin(r"[*&(\[]", _outside_template_args(t))) && return nothing
    any(c -> startswith(c, "initializer_list<"), _scope_suffixes(t)) || return nothing
    return String(t)
end

"""
    list_element(spelled) -> Union{Nothing,String}

The element a spelling of a list of initial values names, in the debug
information's words or the demangler's: the text between the first `<` after
`initializer_list` and the last `>`. `nothing` where there is none.
"""
function list_element(spelled::AbstractString)
    m = match(r"\binitializer_list<\s*(.*\S)\s*>[^>]*$"s, String(spelled))
    return m === nothing ? nothing : String(m.captures[1])
end

"""
    list_string_element(key) -> Union{Nothing,String}

The `basic_string<char, …>` a list of initial values (`list_key`) holds, by its
name without scope, which is what the string is filed under in the metadata's
`ownership` `types`; `nothing` for any other element. The name only nominates:
the compiler says whether the element is text.
"""
function list_string_element(key::AbstractString)
    e = list_element(key)
    e === nothing && return nothing
    e = _strip_top_cv(e)
    occursin(r"[*&(\[]", _outside_template_args(e)) && return nothing
    for c in _scope_suffixes(e)
        (startswith(c, "basic_string<char,") || startswith(c, "basic_string<char>")) && return String(c)
    end
    return nothing
end

"""
    list_inner(key) -> Union{Nothing,String}

The list of initial values a list of them (`list_key`) holds, by its name
without scope: the key the inner list is filed under in the metadata's
`ownership` `lists`. `nothing` for any other element. The name only nominates.
"""
function list_inner(key::AbstractString)
    e = list_element(key)
    e === nothing && return nothing
    k = list_key(e)
    (k === nothing || array_position(e) !== :value) && return nothing
    for c in _scope_suffixes(k)
        startswith(c, "initializer_list<") && return String(c)
    end
    return nothing
end

const _LIST_SCALARS = Set(["bool", "char", "signed char", "unsigned char", "wchar_t", "char8_t", "char16_t", "char32_t",
                           "short", "unsigned short", "int", "unsigned int", "long", "unsigned long", "long long",
                           "unsigned long long", "__int128", "unsigned __int128", "float", "double", "long double",
                           "decltype(nullptr)", "std::nullptr_t"])

"Whether an element's spelling is a `std::pair` or a `std::tuple`, in any inline namespace of `std`."
is_std_pair(e::AbstractString) = occursin(r"^std::(?:\w+::)*(?:pair|tuple)<", String(e))

"""
    list_class_element(key, structs, record_abi) -> Union{Nothing,String}

The key of the class a list of initial values (`list_key`) holds, where the
build has to be asked how one is copied: the name a by-value crossing of the
class would be filed under, its entry in `structs` or `record_abi`, else its
name without scope. `nothing` for an element that is no class by its name (a
scalar, a pointer, an enum), for a string of `char` and an inner list, which
have rows of their own, for a `std::complex` (plain data), and for a
`std::pair` or `std::tuple` this extraction gives no layout: a caller has no
value of one. A class that is plain data is named here too; the compiler says
so, and nothing is filed for it.
"""
function list_class_element(key::AbstractString, structs, record_abi)
    e = list_element(key)
    e === nothing && return nothing
    e = _strip_top_cv(e)
    (isempty(e) || e in _LIST_SCALARS || occursin(r"[*&(\[]", _outside_template_args(e))) && return nothing
    (list_key(e) !== nothing || list_string_element(key) !== nothing || occursin(r"^std::(?:\w+::)*complex<", e)) && return nothing
    cands = _scope_suffixes(e)
    any(c -> haskey(structs, "__enum__" * c), cands) && return nothing
    for c in cands
        haskey(structs, c) || continue
        d = structs[c]
        return (d isa AbstractDict && get(d, "conflict", false) == true) ? nothing : String(c)
    end
    is_std_pair(e) && return nothing
    for c in cands
        haskey(record_abi, c) && return String(c)
    end
    return String(last(cands))
end

"""
    list_tuple_element(key) -> Union{Nothing,String}

The `std::pair<…>` or `std::tuple<…>` a list of initial values (`list_key`) holds,
by its name without scope: the key its row, a container's, is filed under
(`ownership.containers`). `nothing` for any other element.
"""
function list_tuple_element(key::AbstractString)
    e = list_element(key)
    e === nothing && return nothing
    e = _strip_top_cv(e)
    (is_std_pair(e) && !occursin(r"[*&(\[]", _outside_template_args(e))) || return nothing
    for c in _scope_suffixes(e)
        occursin(r"^(?:pair|tuple)<", c) && return String(c)
    end
    return nothing
end

const _CONTAINER_NAME = r"^(?:map|unordered_map|multimap|unordered_multimap|set|unordered_set|multiset|unordered_multiset|deque|list|forward_list|optional|variant)<"

"Whether `name`, a type's name without scope, is one a standard container (or a pair or tuple) has."
is_std_container_name(name::AbstractString) =
    occursin(_CONTAINER_NAME, name) || occursin(r"^(?:pair|tuple)<", name)

# A declared member `name()` by its linkage name, ABI tags allowed.
_declares(syms, name) = any(s -> occursin(name, s), syms)
const _CTR_BEGIN = r"5begin(?:B\d+[A-Za-z0-9_]+)*Ev$"
const _CTR_END = r"3end(?:B\d+[A-Za-z0-9_]+)*Ev$"
const _CTR_HAS_VALUE = r"9has_value(?:B\d+[A-Za-z0-9_]+)*Ev$"
const _CTR_VALUE = r"(?:5value|de)(?:B\d+[A-Za-z0-9_]+)*Ev$"
const _CTR_INDEX = r"5index(?:B\d+[A-Za-z0-9_]+)*Ev$"

# Whether a record's own public declarations look like a container's:
# `begin()` and `end()`, or `has_value()` and a way to the value, or, for a
# class template's specialization, `index()`.
function _declares_container(name, entry)
    entry isa AbstractDict || return false
    syms = String[String(get(r, "symbol", "")) for r in get(entry, "methods", Any[])
                  if r isa AbstractDict && String(get(r, "accessibility", "public")) == "public" && get(r, "deleted", false) != true]
    isempty(syms) && return false
    return (_declares(syms, _CTR_BEGIN) && _declares(syms, _CTR_END)) ||
           (_declares(syms, _CTR_HAS_VALUE) && _declares(syms, _CTR_VALUE)) ||
           (endswith(name, ">") && _declares(syms, _CTR_INDEX))
end

"""
    container_key(c_type, record_abi) -> Union{Nothing,String}

The name a type is filed under in the metadata's `ownership` (its `containers`)
where it MAY be a container a Julia collection stands for, and is none the rules
above have: `c_type` names it by value or by one reference (`&`, `&&`), and the key
is its spelling with that reference and the cv-qualifiers cut. `nothing` for
anything else, a pointer to one included.

This only NOMINATES: a standard container that is not contiguous, an optional or
a variant by its name; a library's own class by what it declares
(`record_abi`'s `methods`: `begin()` and `end()`, `has_value()` and `value()` or
`*x`, `index()` on a template). Whether the type IS one, which kind and of what,
is the build's compiler's answer (`OwnershipUnit.CONTAINER_PREAMBLE`), so a caller
acts on the `containers` entry filed under this key, never on the key alone. A
`std::vector` is `array_key`'s, and has an entry under that same key where its
elements are no plain data. A pair or a tuple at a position of its own is none:
it keeps its struct.
"""
function container_key(c_type::AbstractString, record_abi)
    t = _strip_top_cv(String(c_type))
    isempty(t) && return nothing
    t = endswith(t, "&&") ? chop(t; tail = 2) : endswith(t, "&") ? chop(t) : t
    t = _strip_top_cv(t)
    (isempty(t) || occursin(r"[*&(\[]", _outside_template_args(t))) && return nothing
    cands = _scope_suffixes(t)
    any(c -> occursin(_CONTAINER_NAME, c), cands) && return String(t)
    any(c -> occursin(r"^(?:vector|array|initializer_list|span|function|basic_string|basic_string_view|shared_ptr|unique_ptr|pair|tuple)<", c),
        cands) && return nothing
    for c in cands
        entry = get(record_abi, c, nothing)
        entry === nothing && continue
        return _declares_container(c, entry) && !_declares_text_view(entry) ? String(t) : nothing
    end
    return nothing
end

"""
    pointed_container(c_type) -> Union{Nothing,String}

The name a container that `c_type` points at is filed under in the metadata's
`ownership`: that of an `array_key`, or of a standard container by its name
(`container_key`), named by exactly one pointer (`std::vector<T>*`, `const
std::map<K, V>*`). `nothing` for anything else.

A wrapper converts no Julia value there: C++ may keep the address, and may be given a
null one. It is asked so that the caller has an object to pass: the build describes the
type where nothing else names it (`OwnershipUnit.plan`), and the module makes one
(`_container_makers`). An optional and a variant are values, with no maker, and a
library's own container class has its constructors: neither is named here.
"""
function pointed_container(c_type::AbstractString)
    # (`T *const` is the same pointer: only what follows the declarator is cut.)
    t = String(replace(strip(String(c_type)), r"(?:\s*\b(?:const|volatile))+$" => ""))
    endswith(t, "*") || return nothing
    t = _strip_top_cv(String(strip(chop(t))))
    array_position(t) === :value || return nothing
    key = array_key(t)
    key === nothing || return key
    any(c -> occursin(_CONTAINER_NAME, c) && !occursin(r"^(?:optional|variant)<", c), _scope_suffixes(t)) || return nothing
    return container_key(t, Dict{String,Any}())
end

"""
    array_position(c_type) -> Symbol

How `c_type`, which names an array (`array_key`), takes or returns it:
`:value`, `:const_ref`, `:rvalue_ref`, or `:ref` (a reference the function may
write through). The first three are where a wrapper builds one from a Julia
vector for the length of the call; a `:value` or `:const_ref` return is read
into one.
"""
array_position(c_type::AbstractString)::Symbol = std_function_position(c_type)

"""
    std_function_key(c_type) -> Union{Nothing,String}

The name a `std::function` type is filed under in the metadata's `ownership`
when `c_type` names one by value, by reference (`&`, `&&`) or by pointer:
its spelling with one declarator and the cv-qualifiers cut
(`const function<int (int)>&` gives `function<int (int)>`), which is what
`owned_key` answers for the same type taken by value. `nothing` for anything
else, a pointer to a pointer included.

Only the NAME is read here, and a library may have a `function<…>` template
of its own. Whether the type is the standard one is the build's compiler's
answer (`OwnershipUnit`: the row's `function` facts exist only for a
specialization of `std::function`), so a caller acts on the facts filed under
this key, never on the key alone.
"""
function std_function_key(c_type::AbstractString)
    t = _strip_top_cv(String(c_type))
    isempty(t) && return nothing
    t = endswith(t, "&&") ? chop(t; tail = 2) : (endswith(t, "&") || endswith(t, "*")) ? chop(t) : t
    t = _strip_top_cv(t)
    occursin(r"[*&(\[]", _outside_template_args(t)) && return nothing
    any(c -> startswith(c, "function<"), _scope_suffixes(t)) || return nothing
    return String(t)
end

"""
    std_function_position(c_type) -> Symbol

How `c_type`, which names a `std::function` (`std_function_key`), takes it:
`:value`, `:const_ref` (`const F&`), `:rvalue_ref` (`F&&`), `:ref` (`F&`, which
the function may write to), or `:pointer`.
"""
function std_function_position(c_type::AbstractString)::Symbol
    # Cut only what follows the declarator (`F *const`): the `const` in front
    # of `const F&` is the referenced type's.
    t = String(replace(strip(String(c_type)), r"(?:\s+(?:const|volatile))+$" => ""))
    endswith(t, "&&") && return :rvalue_ref
    endswith(t, "*") && return :pointer
    endswith(t, "&") || return :value
    core = strip(chop(t))
    return (occursin(r"^const\s", core) || occursin(r"\sconst$", core)) ? :const_ref : :ref
end

"""
    takes_object_address(c_type, structs, record_abi) -> Bool

Whether a by-value parameter of `c_type` reaches its thunk as an ADDRESS the
caller supplies, with no Julia value of the record to pass: a record C++
passes by invisible reference (`:indirect`) that has no layout here, whose
thunk slot holds the object's address (`std::function<int (int)>`, a class
only declared). Not an STL container (`_stl_by_value`, which has its own
`ByValue` conversion), and not a record with a layout, which crosses as its
bytes.

The wrapper converts such an argument like any pointer
(`JITManager.pointer_arg`). Passed as it came, a Julia function or a struct
value given for a `std::function` was boxed, and the box read as the object.
"""
function takes_object_address(c_type::AbstractString, structs, record_abi)::Bool
    t = _strip_top_cv(String(c_type))
    _table_entry(t, structs)[1] === :missing || return false
    return by_value_crossing(t, structs, record_abi)[1] === :indirect
end

# An STL container returned by value: `by_value_crossing`'s STL branch, which
# answers `:direct` because the container has no layout of its own here. Its
# thunk returns a byte blob of the container's size, and a blob over 16 bytes
# was demoted by LLVM's backend to a hidden pointer to ITS temporary: the same
# bytewise move. `record_abi` says whether C++ returns it by reference.
_stl_by_value(ret_c) = (t = _strip_top_cv(String(ret_c));
                        !occursin(r"[*&(\[]", _outside_template_args(t)) && get_stl_container_size(t) > 0)

"""
    thunk_symbol(mangled, in_caller_buffer) -> String

The thunk's own name (`<mangled>_thunk`), and `<mangled>_thunk_inplace` for one
that constructs its return in the caller's buffer (`returns_in_caller_buffer`).
The two calling shapes differ (`T ciface(void**)` or `void ciface(T*, void**)`
against `void ciface(void**)` with the buffer in slot 0), and a wrapper
generated for one must never reach the other: under a new name, a stale call
fails as a missing thunk instead of passing its arguments where the buffer
goes. The C interface MLIR exports is `_mlir_ciface_` followed by this.
"""
thunk_symbol(mangled::AbstractString, in_caller_buffer::Bool) =
    in_caller_buffer ? "$(mangled)_thunk_inplace" : "$(mangled)_thunk"

"""
    _byte_region_size(key, structs) -> Union{Int,Nothing}

`N` when the record `key` names has no body a thunk can type field by field, so
StructGen emits it as `!llvm.array<N x i8>`: a union, a bitfield record, or
overlapping members. `nothing` for a record with a real body.

By value such a region must not cross as that array. LLVM splits an array
argument into one register per element, so the callee read only the first
byte, and on Win64 a size passed by reference arrived as that byte read as an
address (abi_fuzz X2). It crosses as `_byte_blob_type(N)` instead, a packed
struct of the same bytes, which the dialect's SysV and Win64 classifiers
place as C does for a record without float members.
"""
function _byte_region_size(key, structs)
    (key === nothing || !haskey(structs, key)) && return nothing
    def = StructGen.get_struct_definition_string(String(key), structs[key], structs)
    m = match(r"^!llvm\.array<(\d+) x i8>$", def)
    return m === nothing ? nothing : parse(Int, m.captures[1])
end

# A SIMD vector by value (`crosses_as_vector`: a parameter or return): its `c_type`
# is the array of its lanes, which the thunk would pass as `!llvm.array`, and
# LLVM splits an array operand into one register per lane (abi_fuzz X2), where
# C passes one vector register (SysV) or a pointer (Win64).
const _BARE_VECTOR_PHRASE = "a SIMD vector, which a thunk would pass lane by lane as an array"

# A 128-bit integer by value under Win64. The thunk declares its callee taking
# and returning `i128`, which LLVM places as clang's callee reads it on SysV
# (two registers, or the stack at a 16-byte boundary) and on AAPCS64. For
# MinGW clang's callee takes a POINTER to the value and returns it in XMM0
# (`<2 x i64>`), while LLVM passes an `i128` operand's two halves in RCX and
# RDX and reads the result from RAX: the callee would read the low half as an
# address. (`clang --target=x86_64-w64-windows-gnu -S -emit-llvm` on both
# sides; no Windows host has run it.) Refused until the thunk states that shape.
const _WIN64_INT128_PHRASE = "a 128-bit integer, which Win64 passes by reference and returns in XMM0 " *
                             "where a thunk would pass its two halves in registers"
_is_int128(c_type) = map_cpp_type(_strip_top_cv(String(c_type))) == "i128"

# The floating scalars wider than `double`: `long double` (x87's 80 bits on
# x86-64, binary128 on AArch64) and the binary128 types. No Julia type holds
# one, so `by_value_crossing` answers `:opaque` for them as for a record it
# cannot type, and `thunk_crossings` must not explain them as a record whose
# layout is missing: that sent a reader to `-fstandalone-debug`, which cannot
# change a scalar (imath, boostmultiprecision, yamlcpp).
const UNHELD_FLOAT_SCALARS = ("long double", "__float128", "_Float128")

"""
    unheld_float_scalar(c_type) -> Union{String,Nothing}

The spelling in `UNHELD_FLOAT_SCALARS` that `c_type` is with its top-level
`const`/`volatile` removed, or `nothing`. A pointer or reference to one is an
address and gives `nothing`.
"""
function unheld_float_scalar(c_type)
    t = _strip_top_cv(String(c_type))
    return t in UNHELD_FLOAT_SCALARS ? t : nothing
end

"""
    unheld_float_note(types) -> String

Why a by-value crossing of the scalars `types` (`UNHELD_FLOAT_SCALARS`) is
refused, as a clause: "Julia has no type for `long double`, and neither a
`ccall` nor a thunk carries one by value".
"""
unheld_float_note(types) =
    "Julia has no type for " * join(("`$t`" for t in types), " or ") *
    ", and neither a `ccall` nor a thunk carries one by value"

# "takes `long double` x by value", naming the parameter; an unnamed one by its
# place ("takes `long double` by value as parameter 2").
_unheld_param_phrase(t::AbstractString, name::AbstractString, i::Integer) =
    isempty(name) ? "takes `$t` by value as parameter $i" : "takes `$t` $name by value"

# What kept the build from laying out the record `c_type` names, whose definition
# is in the DWARF (`Compiler._promote_toolchain_records!`), or `nothing`.
function _layout_stopped(c_type::AbstractString, record_abi)
    for c in _scope_suffixes(_strip_top_cv(c_type))
        facts = get(record_abi, c, nothing)
        facts isa AbstractDict && return get(facts, "layout_stopped", nothing)
    end
    return nothing
end

"""
    thunk_crossings(func, structs, record_abi) -> NamedTuple

The per-function answer both generators act on: `params` (one
`by_value_crossing` per DWARF parameter, `this` excluded), `ret`, and `trap` —
a human-readable reason when some crossing is `:opaque` or `:conflict`, when
the return is `:indirect` (an sret the thunk does not model), or when a
`:layout` record is one this host's convention refuses (`sysv_trap_reason`:
a SysV class DWARF does not settle or no statement states, or a `long double`
record returned in st0), or when a bare SIMD vector crosses by value
(`_BARE_VECTOR_PHRASE`, on every host) or a 128-bit integer does under Win64
(`_WIN64_INT128_PHRASE`), else `nothing`. `scalar_trap`, `layout_trap`, `abi_trap` and
`conflict_trap` split `trap` by cause, because the Julia stub explains them differently:
`scalar_trap` names each position (a parameter by name, or the return) where a
`long double` or binary128 scalar crosses by value (`UNHELD_FLOAT_SCALARS`, and
`scalar_types` which ones), which no call path carries and no flag changes;
`layout_trap` holds the reasons it has always explained as a layout missing
from DWARF, which a build flag can recover; `unlaid_trap` the records whose
definition is there and whose layout the build could not assemble, each with
what stopped it (`record_abi`'s `layout_stopped`); `abi_trap` the convention's own
refusals, which a shim taking a pointer or returning a `double` gets around;
and `conflict_trap` the names several types share, which no flag can. `abi`
is the convention asked (`host_record_abi()` unless a test asks for another).
With `class_raii` (`JLCSIRGenerator._collect_class_raii`, which the thunk
generator and GeneratorCpp both pass), a parameter of a class no temporary can
be made for (`:uncopyable`) is an `abi_trap` too: a shim taking a pointer is
the way around it.
"""
function thunk_crossings(func, structs, record_abi; abi::Symbol = host_record_abi(), class_raii = nothing)
    # Typed so the thunk generator can prepend `this` as (:direct, nothing).
    params = Tuple{Symbol,Union{Nothing,String}}[
        by_value_crossing(String(get(p, "c_type", "")), structs, record_abi; abi, class_raii)
        for p in get(func, "parameters", [])]
    ret_c = String(get(get(func, "return_type", Dict()), "c_type", "void"))
    ret = by_value_crossing(ret_c, structs, record_abi; abi, ret = true)
    reasons = String[]
    abi_reasons = String[]
    unlaid = String[]
    # A record without a layout: its definition is missing, or the build says
    # what kept it from being laid out.
    no_layout(phrase, c) = (why = _layout_stopped(c, record_abi);
                            why === nothing ? push!(reasons, phrase) : push!(unlaid, "$phrase, and $why"))
    # A `long double` or binary128 scalar by value, by position: it is no
    # record, and its reason is its own (`unheld_float_note`).
    scalars = String[]
    scalar_types = String[]
    # A record C++ passes by invisible reference (`DW_CC_pass_by_reference`)
    # crosses as a pointer on every convention, so it needs no class: asked
    # anyway, AAPCS64 refused a memberless class with a virtual base (`VB`)
    # that it passed by address until the record gained an entry (2026-11-14).
    by_ref(c, key) = record_passes_by_reference(c, key, record_abi)
    for (i, (p, (k, key))) in enumerate(zip(get(func, "parameters", []), params))
        if k === :opaque
            s = unheld_float_scalar(get(p, "c_type", ""))
            if s === nothing
                no_layout("takes `$(get(p, "c_type", "?"))` by value", String(get(p, "c_type", "")))
            else
                push!(scalars, _unheld_param_phrase(s, String(get(p, "name", "")), i))
                push!(scalar_types, s)
            end
        end
        k === :uncopyable && push!(abi_reasons, "takes `$(get(p, "c_type", "?"))` by value, and `$key` " *
                                                "cannot be passed by value: $(get(class_raii[key], :why, "no temporary of it can be made"))")
        if k === :layout && !by_ref(String(get(p, "c_type", "")), key)
            why = sysv_trap_reason(key, structs; ret = false, abi)
            why === nothing || push!(abi_reasons, "takes `$(get(p, "c_type", "?"))` by value, $why")
        end
        crosses_as_vector(p) &&
            push!(abi_reasons, "takes `$(get(p, "c_type", "?"))` by value, $(_BARE_VECTOR_PHRASE)")
        abi === :win64 && _is_int128(get(p, "c_type", "")) &&
            push!(abi_reasons, "takes `$(get(p, "c_type", "?"))` by value, $(_WIN64_INT128_PHRASE)")
    end
    abi === :win64 && _is_int128(ret_c) &&
        push!(abi_reasons, "returns `$ret_c` by value, $(_WIN64_INT128_PHRASE)")
    if ret[1] === :opaque
        s = unheld_float_scalar(ret_c)
        s === nothing ? no_layout("returns `$ret_c` by value", ret_c) :
                        (push!(scalars, "returns `$s` by value"); push!(scalar_types, s))
    end
    if ret[1] === :layout && !by_ref(ret_c, ret[2])
        why = sysv_trap_reason(ret[2], structs; ret = true, abi)
        why === nothing || push!(abi_reasons, "returns `$ret_c` by value, $why")
    end
    crosses_as_vector(get(func, "return_type", Dict())) &&
        push!(abi_reasons, "returns `$ret_c` by value, $(_BARE_VECTOR_PHRASE)")
    # A `std::function` whose size the DWARF gave is built in the caller's
    # buffer (`returned_std_function_bytes`); any other such return has no
    # buffer the thunk could pass.
    (ret[1] === :indirect && returned_std_function_bytes(ret_c, record_abi) == 0) && no_layout(
        "returns `$ret_c` by value, which C++ returns through a hidden pointer the thunk does not pass", ret_c)
    conflicts = conflict_crossings(func, structs)
    unique!(scalar_types)
    scalar_trap = isempty(scalars) ? nothing : join(scalars, " and ")
    all_reasons = vcat(scalar_trap === nothing ? String[] : ["$scalar_trap: $(unheld_float_note(scalar_types))"],
                       reasons, unlaid, abi_reasons, conflicts)
    return (params = params, ret = ret,
            trap = isempty(all_reasons) ? nothing : join(all_reasons, "; "),
            scalar_trap = scalar_trap, scalar_types = scalar_types,
            layout_trap = isempty(reasons) ? nothing : join(reasons, "; "),
            unlaid_trap = isempty(unlaid) ? nothing : join(unlaid, "; "),
            abi_trap = isempty(abi_reasons) ? nothing : join(abi_reasons, "; "),
            conflict_trap = isempty(conflicts) ? nothing : join(conflicts, "; "))
end


const _UNSIGNED_JULIA_INTS = ("Bool", "UInt8", "UInt16", "Cuchar", "Cushort", "Cwchar_t")

"""
    _enum_mlir_int(entry) -> String

The integer an enum crosses a thunk as: `i8`, `i16`, `i32` or `i64`, by the
entry's `byte_size`, else by its `julia_type`, else `i32`. Never a struct:
`map_cpp_type` answers `!llvm.struct<"Int8">` for a Julia type name it does not
know, and a record is passed by another rule than an integer is.
"""
function _enum_mlir_int(entry)::String
    n = try _parse_byte_size(get(entry, "byte_size", "0")) catch; 0 end
    if !(n in (1, 2, 4, 8))
        jt = String(get(entry, "julia_type", "Cint"))
        n = jt in ("Int8", "UInt8", "Cchar", "Cuchar", "Bool") ? 1 :
            jt in ("Int16", "UInt16", "Cshort", "Cushort") ? 2 :
            jt in ("Int64", "UInt64", "Clonglong", "Culonglong") ? 8 :
            jt in ("Clong", "Culong") ? sizeof(Clong) : 4
    end
    return "i$(8 * n)"
end

"""
    _narrow_int_extension(mlir_t, desc) -> Union{Nothing,String}

`"zext"` or `"sext"` for an integer argument narrower than `int` (`i1`, `i8`,
`i16`), `nothing` for anything else. `desc` is the parameter (its `julia_type`
and `c_type`) or an enum's entry (`julia_type`, `underlying_type`). Unsigned
types, `bool` and the unsigned character types zero-extend; plain `char`
follows the host (`Cchar`); everything else sign-extends.
"""
function _narrow_int_extension(mlir_t::AbstractString, desc)
    mlir_t in ("i1", "i8", "i16") || return nothing
    mlir_t == "i1" && return "zext"
    ct = _sysv_norm(String(get(desc, "underlying_type", get(desc, "c_type", ""))))
    ct = replace(ct, r"^const " => "")
    # The character types by their C spelling first: the metadata spells a
    # plain `char` parameter `UInt8` and a `signed char` one `Cchar`, and the
    # wrapper passes the host's `char` (`Wrapper._char_param_ctype`).
    ct == "char" && return Cchar <: Signed ? "sext" : "zext"
    ct == "signed char" && return "sext"
    jt = String(get(desc, "julia_type", ""))
    jt in _UNSIGNED_JULIA_INTS && return "zext"
    jt in ("Int8", "Int16", "Cshort") && return "sext"
    jt == "Cchar" && return Cchar <: Signed ? "sext" : "zext"
    (startswith(ct, "unsigned") || startswith(ct, "uint") || ct in ("bool", "_Bool", "char8_t", "char16_t") ||
     endswith(ct, " unsigned int") || endswith(ct, " unsigned")) && return "zext"
    ct == "char" && return Cchar <: Signed ? "sext" : "zext"
    return "sext"
end

"""
    _has_receiver(func, structs) -> Bool

True only when `func`'s enclosing scope is a real class/struct, i.e. when the
Itanium ABI actually passes a `this` pointer.

`is_method` is a **string heuristic** upstream — `contains(_name_prefix(demangled),
"::")` ([Compiler/Metadata.jl](../../Builder/Compiler/Metadata.jl)) — and Itanium mangles a
namespace-scoped free function and a static member identically
(`_ZN5ImGui10GetVersionEv` vs `_ZN3Obj3getEv`), so it is true for both. Only one
of them has a receiver. DWARF does distinguish them (`DW_TAG_namespace` vs
`DW_TAG_class_type`), but the extractor records neither that nor
`DW_AT_object_pointer`, so the aggregate table is the witness available here — a
namespace is never a key in it. This mirrors the `struct_types` gate the Julia
generator already applies (`GeneratorCpp.jl`, "If it's a namespace name (e.g.
\"pugi\") rather than a class, skip").

Note the aggregate table is keyed on the **bare** type name (`xml_document`),
while `class` carries the full scope (`pugi::xml_document`), so every `::`
suffix is tried. Splitting is angle-bracket-depth aware — a naive `split("::")`
cuts `std::vector<std::string>` at the inner separator. Trying every suffix is
deliberately a superset of the Julia generator's `bare_class`/`safe_class`
check: this gate can only over-admit relative to it, never wrongly deny a real
method its receiver (the failure that direction is silent argument shifting).
"""
function _has_receiver(func, structs)::Bool
    # A constructor or destructor ALWAYS has a receiver — that is a fact about
    # C++, not an inference from the aggregate table, so it is checked FIRST and
    # independently. It matters because the table is not a complete list of the
    # library's classes: a .cpp-local polymorphic class gets no type DIE, so
    # box2d's internal contact subclasses (`b2CircleContact` and six siblings)
    # are absent from it and their destructors were emitted as ZERO-ARGUMENT
    # wrappers — the same shape as the adjustor-thunk bug, found the same day
    # (2026-08-13) by rebuilding box2d for the first time since Jul 17.
    _is_ctor_or_dtor(func) && return true
    # Definition DIE fact. `false` is a static member: the aggregate table
    # still contains the class, and the heuristic below would synthesize a
    # phantom `this` that shifts every argument. `true` is an instance method.
    # Absent (no definition DIE, or a C function) keeps the heuristic.
    hop = get(func, "has_object_pointer", nothing)
    hop isa Bool && return hop
    cls = String(get(func, "class", ""))
    isempty(cls) && return false
    for cand in _scope_suffixes(cls)
        _fuzzy_struct_lookup(cand, structs) !== nothing && return true
    end
    return false
end

"""
    _is_ctor_or_dtor(func) -> Bool

True when `func` is a constructor or destructor, from the demangled `class` and
`name` metadata alone.

**This predicate is duplicated in `GeneratorCpp.jl` and the two copies MUST
agree** — they decide the same argument array from opposite ends of the
pipeline, which is the `ffe_call`/`try_call` hazard shape. The duplication is
deliberate (the generators are isolated on purpose); the protection is
`test_symbol_hygiene.jl` §"Both receiver gates agree", which drives BOTH gates
over every Hub package's metadata and fails on any disagreement.

Tests, and why each is safe in the dangerous direction (a false positive
synthesizes `this` for a free function and shifts every argument):

  * **Destructor** — the name begins with `~`. Nothing else in C++ does. This is
    the same test `GeneratorCpp.jl`'s deleter scan and `_collect_class_raii`
    already use, so all readers of this metadata agree.
  * **Constructor** — the name equals the class's own bare name. A member
    function may not share its class's name; that IS the constructor, so there
    is no false positive to have.

Template arguments are stripped from the class before comparing, because the
demangler prints `Box<int>::Box()` — name `Box`, class `Box<int>`.
"""
function _is_ctor_or_dtor(func)::Bool
    cls   = String(get(func, "class", ""))
    fname = String(get(func, "name", ""))
    (isempty(cls) || isempty(fname)) && return false
    startswith(fname, "~") && return true
    return fname == _bare_type_name(cls)
end

"""
    _bare_type_name(cls) -> String

The innermost `::` component of a scope with template arguments removed:
`std::vector<int, std::allocator<int> >` → `vector`, `pugi::xml_document` →
`xml_document`. Splitting is angle-bracket aware (via [`_scope_suffixes`]), so
a separator inside `<>` is not a cut point.
"""
function _bare_type_name(cls::AbstractString)::String
    inner = last(_scope_suffixes(cls))
    i = findfirst('<', inner)
    return String(strip(i === nothing ? inner : inner[1:prevind(inner, i)]))
end


"""
    _dwarf_member_offsets(info) -> Vector{Int}

Where each member of a tiled (`StructGen.is_struct_packed`) record sits in the
Julia value, which is the C layout: its DWARF byte offset, or, for a member with
none (a bitfield), where the tiled body puts it (`get_julia_offsets(info,
true)`). `is_struct_packed` admits only records whose tiling agrees with every
DWARF offset and bitfield, so the two cannot disagree.

The fallback used to be the aligned guess for the whole record. It read a
`#pragma pack(1) {unsigned; unsigned long long : 7}`'s unit from offset 8, where
C and the body have it at 4, and the callee got the bytes after it (abi_fuzz X9).
"""
function _dwarf_member_offsets(info)
    members = get(info, "members", [])
    tiled = StructGen.get_julia_offsets(info, true)
    offs = Int[]
    for (i, m) in enumerate(members)
        o = get(m, "offset", nothing)
        push!(offs, o === nothing ? tiled[i] :
                    o isa Integer ? Int(o) : _parse_byte_size(string(o)))
    end
    return offs
end

"""
    _byte_blob_type(byte_size) -> String

Generate a packed MLIR struct type of exactly `byte_size` bytes.
Uses i64 chunks with i8 remainder for compactness.
"""
function _byte_blob_type(byte_size::Int)
    byte_size <= 0 && return "!llvm.ptr"
    n_i64 = div(byte_size, 8)
    n_rem = byte_size % 8
    parts = fill("i64", n_i64)
    for _ in 1:n_rem
        push!(parts, "i8")
    end
    return "!llvm.struct<packed ($(join(parts, ", ")))>"
end

function _parse_byte_size(s::AbstractString)
    startswith(s, "0x") ? parse(Int, s[3:end], base=16) : parse(Int, s)
end

"""
    _vtable_only_refusal(has_slot, vcall_ok, is_method, has_raii, record_return, arg_types)
        -> Union{Nothing,String}

Why a pure virtual member function gets no thunk, or `nothing` when its
thunk is a `jlcs.vcall`: the row brought no slot, or its signature is one the
op's lowering does not carry (a record by value in either direction, a class
with a destructor by value). A virtual with a definition falls back to a call
by symbol there; a pure one has nothing to fall back to.
"""
function _vtable_only_refusal(has_slot::Bool, vcall_ok::Bool, is_method::Bool, has_raii::Bool,
                              record_return::Bool, arg_types)
    has_slot || return "its row records no vtable slot"
    vcall_ok && return nothing
    what = (!is_method || isempty(arg_types)) ? "has no object to dispatch on" :
           has_raii ? "takes a class with a destructor by value" :
           record_return ? "returns a record by value" : "takes a record by value"
    return "it is pure virtual and $what; a call through the vtable carries scalars and pointers only, " *
           "and a pure virtual has no symbol to call instead"
end

function generate_function_thunks(functions::Vector, structs::Any=Dict(); may_throw::Bool=false,
                                  class_raii::Dict{String,Dict{Symbol,String}}=Dict{String,Dict{Symbol,String}}(),
                                  vcall_info::AbstractDict=Dict{String,Any}(),
                                  record_abi::AbstractDict=Dict{String,Any}(),
                                  abi::Symbol=host_record_abi(),
                                  predeclared=(),
                                  refused::Union{Nothing,AbstractDict}=nothing)
    # The convention the thunks are generated for: the host's, since they run
    # in this process. Every record crossing is refused or stated under it
    # (`thunk_crossings`, `record_statement`); a test passes another to see
    # what the generator would emit there.
    abi in (:sysv, :win64, :aapcs64) ||
        throw(ArgumentError("unknown record ABI `$abi`; expected :sysv, :win64 or :aapcs64"))
    args_attr, ret_attr = record_statement_attrs(abi)
    io = IOBuffer()
    println(io, "// Function Thunks")

    generated = Set{String}()
    # Every symbol the module declares: the caller's (`predeclared`, what it
    # declared before this pass) and each callee declared below. And the
    # constructors and destructors the scopes below call, with the number of
    # pointers each takes. Such a callee's only declaration used to be its own
    # thunk's, and a thunk the wrapper does not bind is not emitted: the module
    # then called a symbol it never declared, and translating it to LLVM IR
    # dereferenced null (`using` of the wrapper died, 2026-11-17). They are
    # declared after the loop, once each.
    declared = Set{String}(String(s) for s in predeclared)
    lifetime_callees = Dict{String,Int}()

    for func in functions
        name = get(func, "name", "")
        mangled = get(func, "mangled", name)

        if mangled in generated
            continue
        end

        # Skip varargs functions — they use va_start/va_end which MLIR cannot handle.
        # These are already routed through direct ccall via varargs interception.
        if get(func, "is_vararg", false)
            continue
        end

        push!(generated, mangled)

        # A function with a by-value record the thunk cannot type gets no
        # thunk: every spelling of one would be a wrong call. GeneratorCpp
        # reaches the same verdict and emits a trap. The line stays in the
        # .mlir, which is the file a debugger shows.
        crossings = thunk_crossings(func, structs, record_abi; abi, class_raii)
        if crossings.trap !== nothing
            println(io, "// no thunk for $(mangled): $(replace(crossings.trap, '\n' => ' '))")
            println(io, "")
            refused === nothing || (refused[String(mangled)] = String(crossings.trap))
            continue
        end

        params = copy(get(func, "parameters", []))
        # One crossing per entry of `params`, kept aligned when `this` is added.
        param_kinds = copy(crossings.params)
        ret_info = get(func, "return_type", Dict())
        is_method = get(func, "is_method", false)

        # The receiver gate must match the Julia wrapper's, or the two sides
        # disagree about the arg array. Synthesizing `this` for a namespace-scoped
        # free function emits a thunk that loads args_ptr[0] and DEREFERENCES it,
        # while the Julia wrapper — which DOES check (`struct_types`,
        # GeneratorCpp.jl) — correctly emits zero arguments and passes an EMPTY
        # `Ptr{Cvoid}[]`. Slot 0 is then read past the end of that array and the
        # second load segfaults on the first call. Found on Dear ImGui 2026-08-08:
        # 788 thunked `ImGui::` functions, 174 of them zero-arg (immediate SIGSEGV
        # on any call), the remaining 614 with every argument shifted one slot.
        # Two generators, one guard — the same shape as `ffe_call`/`try_call`
        # carrying independent copies of the SysV coercion.
        if is_method && _has_receiver(func, structs)
            if isempty(params) || get(params[1], "name", "") != "this"
                pushfirst!(params, Dict("c_type" => "void*", "name" => "this"))
                pushfirst!(param_kinds, (:direct, nothing))
            end
        end

        # Per-param scope-RAII decision: a by-value class param whose class has
        # an emitted destructor is non-trivial for the purposes of calls under
        # the Itanium ABI — the callee expects a POINTER to a caller-owned
        # temporary, not raw bits in registers. Passing the raw struct (the old
        # behavior) miscompiled those calls. The producer builds the temporary
        # as `value_temporary` decided for the class (its copy constructor, its
        # move constructor when C++ has no copy, its bytes only where the copy
        # is trivial), passes its address, and destructs it after the call via
        # jlcs.scope. The class is found by its table key, which is how a
        # parameter names it: looked up by the parameter's spelling, a class in
        # a namespace (`NRes` for `ns::NRes`) never matched and went as bytes.
        # nothing = not an RAII param; NamedTuple = transform it.
        raii_specs = Vector{Any}(nothing, length(params))
        # What the slot is loaded as, per param, decided once here and read by
        # the call builder below: `nothing` for an ignored param, else
        # (type, packed, struct_info). The call builder used to recompute it,
        # which is how the two ends of one argument drift apart.
        param_load = Vector{Any}(nothing, length(params))

        arg_types = String[]
        for (pi, p) in enumerate(params)
            kind, rec_key = param_kinds[pi]
            # An empty record by value. SysV: clang drops it, so the slot is
            # not read and nothing is passed; later arguments keep their
            # registers. Win64 (`:regpad`): clang still passes an iN, and the
            # byte has no state, so the call gets a zero of that width. Either
            # way the Julia side still fills the slot, and the slot offset of
            # every later argument counts it.
            kind === :ignore && continue
            if kind === :regpad
                mlir_t = String(rec_key)
                param_load[pi] = (type = mlir_t, packed = false, info = nothing,
                                  address = false, pad = true)
                push!(arg_types, mlir_t)
                continue
            end

            t = get(p, "c_type", "void*")
            # The qualifiers of a by-value parameter are cut before the table:
            # a definition's DWARF keeps them (`const double x`), `map_cpp_type`
            # has no entry for a qualified spelling, and its `!llvm.ptr`
            # fallback passed the value in an integer register where the
            # callee reads a floating one (`scaled(2.5, 4)` was 0.0,
            # 2026-11-21). A pointer's or reference's spelling maps the same
            # with or without them.
            mlir_t = map_cpp_type(_strip_top_cv(t), structs)
            s_name = nothing
            lookup_key = nothing
            is_packed_param = false

            # An enum is an integer in C, never a record: it crosses as its
            # underlying integer (`_enum_mlir_int`). Named like a record it
            # took the struct path below, as `!llvm.struct<"E", (i8)>`, and a
            # one-byte record is coerced to a whole register read from one
            # byte of storage: the seven bytes above were stack garbage, and a
            # callee compiled from `enum class E : uint8` reads the argument
            # as `i8 zeroext`, 32 bits wide (Jolt's
            # `BodyManager::GetNumActiveBodies(EBodyType)` indexed an array
            # with it, 2026-11-16).
            if kind === :enum && rec_key !== nothing && haskey(structs, rec_key)
                mlir_t = _enum_mlir_int(structs[rec_key])
            # Resolve full struct type if available
            elseif startswith(mlir_t, "!llvm.struct<\"") && endswith(mlir_t, "\">")
                s_name = something(mlir_struct_name(mlir_t), mlir_t[15:end-2])
                lookup_key = haskey(structs, s_name) ? s_name : (haskey(structs, "__enum__$(s_name)") ? "__enum__$(s_name)" : nothing)
            end
            if lookup_key === nothing && kind === :layout
                # A template or qualified spelling (`Box<double>`,
                # `pugi::xml_node_iterator`) never maps to a named struct, and
                # fell to `!llvm.ptr`: the record's bytes loaded as a pointer.
                s_name = lookup_key = rec_key
            elseif lookup_key === nothing && kind === :enum
                # (Set above. This branch used to spell the enum through
                # `map_cpp_type(julia_type)`, which answers a struct for
                # `Int8` and `UInt16`.)
            elseif kind === :indirect
                mlir_t = "!llvm.ptr"   # Itanium: the callee takes the object's address
            end
            # Laid out, non-trivial for calls, and no destructor to run: the
            # callee still takes a POINTER. `invoke` already put a private copy
            # of the bytes behind the slot (`Ref(arg)`), so that address is the
            # temporary. Passed in registers, the callee read the object's first
            # eightbyte as its address.
            # `:indirect` with an entry is the same record: an empty class with a
            # destructor (`Guard`) has had a one-byte entry since 2026-11-14,
            # and the definition string below must not replace the pointer.
            by_address = kind in (:layout, :indirect) && lookup_key !== nothing &&
                         !haskey(class_raii, lookup_key) &&
                         record_passes_by_reference(t, rec_key, record_abi)
            if by_address
                param_load[pi] = (type = "!llvm.ptr", packed = false, info = nothing, address = true)
                push!(arg_types, "!llvm.ptr")
                continue
            end
            # What the call states about this record's SysV class
            # (`sysv_call_fact`); "" for anything that is not a record by
            # value. The body the record crosses as says nothing the
            # classifier can use, so the facts travel on the call.
            sysv_fact = ""
            if lookup_key !== nothing
                # Scope-RAII takes precedence over both by-value marshalling
                # paths: a class with an emitted destructor is non-trivial
                # for the purposes of calls (Itanium), so the callee expects
                # a POINTER to a caller-owned temporary regardless of byte
                # layout. (is_struct_packed classifies any padding-free
                # struct as "packed", so it must not gate this decision.)
                life = get(class_raii, lookup_key, nothing)
                bsz = try _parse_byte_size(get(structs[lookup_key], "byte_size", "0")) catch; 0 end
                if life !== nothing && get(life, :temp, "") == "caller"
                    # The wrapper made the temporary with the build's own
                    # functions (`JLCSIRGenerator._caller_temporary`,
                    # `CxxObjects.byvalue`) and ends it after the call: the
                    # slot holds its address, which is what the callee
                    # takes. A pointer argument, and nothing to make or end.
                    param_load[pi] = (type = "!llvm.ptr", packed = false, info = nothing,
                                      address = false, sysv = "", ext = nothing)
                    push!(arg_types, "!llvm.ptr")
                    continue
                elseif life !== nothing && bsz > 0
                    # `how` is "copy", "move" or "bits": a class with "none"
                    # trapped above (`:uncopyable`).
                    raii_specs[pi] = (cls = lookup_key, size = bsz,
                                      align = _temporary_align(lookup_key, structs),
                                      dtor = life[:dtor], how = life[:temp],
                                      ctor = get(life, :ctor, ""))
                    mlir_t = "!llvm.ptr"   # Itanium: pass address of the temporary
                elseif StructGen.is_struct_packed(structs[lookup_key])
                    # For packed structs, use LLVM packed type to avoid type mismatch with thunk marshalling
                    mlir_t = StructGen.get_llvm_equivalent_type_string(s_name, structs[lookup_key], structs)
                    # `is_struct_packed` reads the METADATA (the members tile
                    # the record). The body StructGen emits can still be a
                    # byte region: it measures what it emitted, and a member
                    # it could not type sends the record there. A byte region
                    # has no fields to marshal, and `jlcs.marshal_arg` on one
                    # does not verify, which loses the library's whole thunk
                    # module (llama.cpp, 2026-11-21). It crosses as its bytes,
                    # like any byte region (`_byte_blob_type`).
                    br = match(r"^!llvm\.array<(\d+) x i8>$", mlir_t)
                    if br === nothing
                        is_packed_param = true
                    else
                        mlir_t = _byte_blob_type(parse(Int, br.captures[1]))
                    end
                    kind === :layout && (sysv_fact = record_statement(lookup_key, structs; ret = false, abi))
                else
                    # Use FULL definition string to avoid alias parser issues in function signatures
                    mlir_t = StructGen.get_struct_definition_string(s_name, structs[lookup_key], structs)
                    # A union or bitfield record is a byte region; by value it
                    # crosses as a packed struct of its bytes (`_byte_region_size`).
                    br = match(r"^!llvm\.array<(\d+) x i8>$", mlir_t)
                    br === nothing || (mlir_t = _byte_blob_type(parse(Int, br.captures[1])))
                    kind === :layout && (sysv_fact = record_statement(lookup_key, structs; ret = false, abi))
                end
            end

            # An integer narrower than `int` is extended to 32 bits by the
            # CALLER, by its signedness, and the callee is declared taking the
            # `i32` (`_narrow_int_extension`): clang's callees read such an
            # argument 32 bits wide (`i8 zeroext`), and an `i8` operand with no
            # extension leaves the register's upper bits to chance.
            ext = lookup_key === nothing ?
                  _narrow_int_extension(mlir_t, kind === :enum ? structs[rec_key] : p) : nothing
            param_load[pi] = (type = mlir_t, packed = is_packed_param,
                              info = lookup_key === nothing ? nothing : structs[lookup_key],
                              address = false, sysv = sysv_fact, ext = ext)
            push!(arg_types, ext === nothing ? mlir_t : "i32")
        end
        has_raii = any(!isnothing, raii_specs)

        ret_c_type = get(ret_info, "c_type", "void")
        # Qualifiers cut, as for a parameter: `const double f()` returns a double.
        ret_type = map_cpp_type(_strip_top_cv(ret_c_type), structs)

        # Track packed struct return for thunk conversion
        is_packed_ret = false
        ret_packed_type = ""
        ret_aligned_type = ""
        ret_struct_info = nothing
        ret_num_members = 0

        ret_kind, ret_key = crossings.ret
        _ret_named = startswith(ret_type, "!llvm.struct<\"") && endswith(ret_type, "\">")
        # Win64 empty return: the callee's type is iN (`:regpad`), but the
        # thunk stays void and the wrapper builds the singleton. The two types
        # must not be collapsed — declaring the callee void is a different
        # function type than clang emitted.
        callee_discard_ret = ""
        if ret_kind === :ignore || ret_kind === :regpad
            ret_kind === :regpad && (callee_discard_ret = String(ret_key))
            ret_type = ""
        elseif ret_kind === :enum && !_ret_named
            ju = String(get(structs[ret_key], "julia_type", "Cint"))
            ret_type = map_cpp_type(ju == "Any" ? "int" : ju)
            ret_type == "" && (ret_type = "i32")
        elseif ret_kind === :layout && !(_ret_named && haskey(structs, something(mlir_struct_name(ret_type), ret_type[15:end-2])))
            # A template or qualified spelling takes the named-struct path below
            # under its table key. It used to take the fuzzy branch, which
            # always answered with an integer byte blob: `Box<double>` came back
            # from RAX while the callee returned it in XMM0.
            ret_type = mlir_struct_ref(ret_key)
        end

        # Enum return → bare underlying integer, NOT a single-member struct.
        # A struct result (even `struct<(i32)>`) makes MLIR's emit_c_interface
        # use the sret convention (void ciface(T* sret, void** args)), but the
        # Julia side calls the @enum back as a scalar (T ciface(void** args)) —
        # the args pointer lands in the sret slot and the call derefs garbage.
        # Found live: tinyxml2 XMLDocument::Parse → XMLError. Bare int returns
        # by value, matching the scalar ccall; @enum is ABI-identical to its base.
        if startswith(ret_type, "!llvm.struct<\"") && endswith(ret_type, "\">")
            _ename = something(mlir_struct_name(ret_type), ret_type[15:end-2])
            if haskey(structs, "__enum__$(_ename)")
                ju = String(get(structs["__enum__$(_ename)"], "julia_type", "Cint"))
                ret_type = map_cpp_type(ju == "Any" ? "int" : ju)
                ret_type == "" && (ret_type = "i32")
            end
        end

        # Resolve full struct type for return
        if startswith(ret_type, "!llvm.struct<\"") && endswith(ret_type, "\">")
            s_name = something(mlir_struct_name(ret_type), ret_type[15:end-2])
            lookup_key = haskey(structs, s_name) ? s_name : (haskey(structs, "__enum__$(s_name)") ? "__enum__$(s_name)" : nothing)
            if lookup_key !== nothing
                # For packed structs, use LLVM packed type for external decl/ffe_call
                if StructGen.is_struct_packed(structs[lookup_key])
                    ret_type = StructGen.get_llvm_equivalent_type_string(s_name, structs[lookup_key], structs)
                    ret_struct_info = structs[lookup_key]
                    aligned = StructGen.get_llvm_aligned_type_string(s_name, ret_struct_info, structs)
                    lay = StructGen._mlir_layout(aligned, structs)
                    c_size = try _parse_byte_size(string(get(ret_struct_info, "byte_size", "0"))) catch; 0 end
                    # The emitted body can be a byte region although the
                    # metadata tiles (see the parameter path above): it comes
                    # back as its bytes, never through `jlcs.marshal_ret`,
                    # which takes a struct.
                    br = match(r"^!llvm\.array<(\d+) x i8>$", ret_type)
                    if br !== nothing
                        ret_type = _byte_blob_type(parse(Int, br.captures[1]))
                    elseif lay !== nothing && lay[1] == c_size
                        # Padding-free and naturally aligned: the two spellings
                        # are one layout, and the aligned one is what this
                        # thunk has always returned.
                        is_packed_ret = true
                        ret_packed_type = ret_type
                        ret_aligned_type = aligned
                        ret_num_members = length(get(ret_struct_info, "members", []))
                    end
                    # Otherwise the natural layout is NOT the C layout (a
                    # misaligned member: `__attribute__((packed))`). The wrapper
                    # holds the C layout, so the packed value goes back as it
                    # is; re-laying it out wrote an 8-byte `{char; int}` into
                    # a 5-byte Julia value.
                else
                    # Check if the struct has members that can't be sized correctly in MLIR.
                    # When members are template types with size=0, get_struct_definition_string
                    # would produce a struct with wrong total size. Use a byte blob instead.
                    info = structs[lookup_key]
                    byte_size = try _parse_byte_size(get(info, "byte_size", "0")) catch; 0 end
                    members = get(info, "members", [])
                    has_unsizable = any(m -> begin
                        ms = try; s = get(m, "size", 0); s isa String ? parse(Int, s) : s; catch; 0; end
                        ct = strip(replace(get(m, "c_type", ""), r"\bconst\b" => ""))
                        ms == 0 && !endswith(ct, "*") && !endswith(ct, "&") && !occursin(r"^[A-Za-z0-9_]+$", ct)
                    end, members)
                    if has_unsizable && byte_size > 0
                        ret_type = _byte_blob_type(byte_size)
                    else
                        ret_type = StructGen.get_struct_definition_string(s_name, structs[lookup_key], structs)
                        # A union or bitfield record comes back as a packed
                        # struct of its bytes, as it goes in (`_byte_region_size`).
                        br = match(r"^!llvm\.array<(\d+) x i8>$", ret_type)
                        br === nothing || (ret_type = _byte_blob_type(parse(Int, br.captures[1])))
                    end
                end
            end
        elseif ret_type == "!llvm.ptr" && !occursin(r"[*&]", _outside_template_args(ret_c_type)) &&
               ret_c_type != "void" && ret_c_type != "unknown"
            # Template types (e.g. "Matrix<double, -1, -1>") fall through map_cpp_type
            # to !llvm.ptr because they contain non-alphanumeric chars.
            # Fuzzy-match against DWARF struct definitions to recover the correct size.
            # A pointer or reference return IS the address: `path::native()` returns
            # `const std::wstring&`, and the STL fallback below measured the string
            # behind the `&` (`get_stl_container_size` strips it), so the thunk
            # declared a 32-byte return, passed a hidden pointer the callee took
            # for `this`, and handed back a slot on its own stack (Boost.Filesystem,
            # 2026-11-01). Only the type's own declarators count, not an argument's.
            matched_key = _fuzzy_struct_lookup(ret_c_type, structs)
            if matched_key !== nothing
                info = structs[matched_key]
                byte_size = try _parse_byte_size(get(info, "byte_size", "0")) catch; 0 end
                if byte_size > 0
                    ret_type = _byte_blob_type(byte_size)
                end
            else
                # Fallback for known STL containers that might be missing from DWARF struct_defs
                stl_size = stl_value_bytes(ret_c_type, record_abi)
                if stl_size > 0
                    ret_type = _byte_blob_type(stl_size)
                end
            end
        end

        # A record that is non-trivial for the purposes of calls comes back
        # through a hidden pointer — Itanium puts it FIRST, before `this` — and
        # the callee returns void, at every size. The size-based classifier
        # only agrees above 16 bytes (MEMORY class); below that it read EAX
        # while the callee stored the object through whatever the first
        # argument register held. That pointer is the CALLER's buffer, read
        # from argument slot 0 (`returns_in_caller_buffer`): the object is
        # built where it will live and never moved. The thunk returns void.
        ret_sret = ret_type != "" && _returns_in_caller_buffer(ret_c_type, ret_kind, ret_key, record_abi)
        # The SysV class of a record the call itself returns (`sysv_call_fact`).
        # One that comes back through the hidden pointer the thunk passes
        # (`ret_sret`) is no call result, and states nothing.
        ret_fact = ret_kind === :layout && ret_type != "" && !ret_sret && callee_discard_ret == "" ?
                   record_statement(ret_key, structs; ret = true, abi) : ""

        # External declaration uses the actual C type (packed for packed structs).
        # `callee_discard_ret` is the Win64 empty-record return: real on the
        # callee, absent from the thunk.
        ext_ret_type = ret_sret ? "" : (callee_discard_ret != "" ? callee_discard_ret : ret_type)
        ext_mlir_ret = ext_ret_type == "" || ext_ret_type == "!llvm.void" ? "" : "-> $ext_ret_type"

        # Thunk returns aligned type so Julia can read it correctly
        thunk_ret_type = ret_sret ? "" : (is_packed_ret ? ret_aligned_type : ret_type)
        thunk_mlir_ret = thunk_ret_type == "" || thunk_ret_type == "!llvm.void" ? "" : "-> $thunk_ret_type"
        func_ret = ret_sret || ret_type == "" || ret_type == "!llvm.void" ? "" : ret_type
        ret_sret && pushfirst!(arg_types, "!llvm.ptr")

        # The epilogue after a call that returns nothing: plain `return`. A
        # return the callee built in the caller's buffer is already where it
        # belongs (`is_packed_ret` is only ever a layout whose packed and
        # natural spellings are the same bytes).
        emit_void_epilogue = function ()
            println(io, "  return")
        end

        # Whether the call can be a `jlcs.vcall`. Its lowering does no
        # sret/packed ABI coercion, so only scalar/pointer signatures are
        # eligible (`arg_types` has one entry per call operand, so it is
        # empty exactly when the call has none).
        vcall_ok = is_method && !has_raii && !is_packed_ret && !ret_sret &&
                   !isempty(arg_types) &&
                   !occursin("struct", func_ret) &&
                   !any(t -> occursin("struct", t) || occursin("array", t), arg_types)

        # A pure virtual member function (`Compiler._is_vtable_only`) has no
        # symbol: nothing to declare, and no direct call to fall back to where
        # a virtual with a definition keeps one. Its thunk is the `jlcs.vcall`
        # alone, or there is none and the line says why. GeneratorCpp asks the
        # same question of the same code (`JLCSIRGenerator.vtable_only_refusal`)
        # and emits a refusal.
        vtable_only = Compiler._is_vtable_only(func)
        if vtable_only
            why = _vtable_only_refusal(haskey(vcall_info, mangled), vcall_ok, is_method, has_raii,
                                       is_packed_ret || ret_sret || occursin("struct", func_ret), arg_types)
            if why !== nothing
                println(io, "// no thunk for $(mangled): $(why)")
                println(io, "")
                refused === nothing || (refused[String(mangled)] = why)
                continue
            end
        else
            # 1. External Declaration (Real C++ Symbol)
            # Use real mangled name so JIT can link to it
            println(io, "func.func private @$(mangled)($(join(arg_types, ", "))) $ext_mlir_ret")
            push!(declared, String(mangled))
        end

        # 2. Thunk (Exposed to JIT)
        # Append _thunk suffix to avoid collision
        # Add llvm.emit_c_interface to generate _mlir_ciface_ wrapper for invokePacked
        println(io, "func.func @$(thunk_symbol(mangled, ret_sret))(%args_ptr: !llvm.ptr) $(thunk_mlir_ret) attributes { llvm.emit_c_interface } {")
        if ret_sret
            # Slot 0 is the caller's buffer, passed like any pointer argument:
            # the slot holds a pointer to the storage of the buffer's address
            # (`invoke` marshals every argument that way), so `get_field`
            # gives that storage and one load gives the buffer, which is
            # forwarded as the callee's hidden return pointer, never read.
            println(io, "  %sret_cell = \"jlcs.get_field\"(%args_ptr) {fieldOffset = 0 : i64} : (!llvm.ptr) -> !llvm.ptr")
            println(io, "  %sret_slot = llvm.load %sret_cell : !llvm.ptr -> !llvm.ptr")
        end

        # Scope-RAII entry allocas: one caller-owned temporary per non-trivial
        # by-value param, plus (for non-void calls) a slot the call result
        # escapes through — jlcs.scope has no results, so values leave via memory.
        raii_ret_slot_type = ""
        if has_raii
            println(io, "  %raii_one = llvm.mlir.constant(1 : i64) : i64")
            for (pi, spec) in enumerate(raii_specs)
                isnothing(spec) && continue
                # Aligned as the object is (`_temporary_align`): the array's own
                # alignment is 1, and the class's constructor is compiled for an
                # aligned `this`.
                println(io, "  %raii_tmp_$(pi) = llvm.alloca %raii_one x !llvm.array<$(spec.size) x i8> {alignment = $(spec.align)} : (i64) -> !llvm.ptr")
            end
            raii_ret_slot_type = ret_sret ? "" : (is_packed_ret ? ret_packed_type : func_ret)
            if raii_ret_slot_type != ""
                println(io, "  %raii_retslot = llvm.alloca %raii_one x $(raii_ret_slot_type) : (i64) -> !llvm.ptr")
            end
        end

        call_args = String[]
        # One statement per call operand, aligned with `call_args`: the SysV
        # class of a record crossing by value, "" for everything else.
        arg_facts = String[]

        for (i, p) in enumerate(params)
            # The type decided with arg_types above; `nothing` is an ignored
            # empty record, whose slot is never read. The slot OFFSET still
            # counts it, because the Julia side passes every argument.
            load = param_load[i]
            load === nothing && continue
            if get(load, :pad, false)
                println(io, "  %pad_$(i) = llvm.mlir.constant(0 : $(load.type)) : $(load.type)")
                push!(call_args, "%pad_$(i)")
                push!(arg_facts, "")
                continue
            end
            push!(arg_facts, get(load, :sysv, ""))
            mlir_t = load.type
            is_packed_struct = load.packed
            struct_info = load.info

            # Argument slot read. The ciface convention hands the thunk a
            # `void**`, so slot i-1 is a field at byte offset 8*(i-1) — which
            # is what jlcs.get_field says, in one op, instead of a constant
            # plus a pointer-scaled GEP plus a load. Same address arithmetic:
            # `getelementptr ptr, ptr %args, i64 N` and
            # `getelementptr i8, ptr %args, i64 8N` compute the same address,
            # and the emitted machine code is instruction-identical (proven
            # per-shape in test_jlcs_producers.jl §E).
            #
            # This is the op stating the convention that CLAUDE.md records as
            # having cost a debugging session: the result is the address of
            # the argument's STORAGE, so scalars and pointers both need the
            # second load below. The .mlir is the debugger's source file, so
            # what is written here is what gdb shows at the breakpoint.
            # Slot 0 is the caller's return buffer when the thunk has one.
            slot_off = 8 * (i - 1 + (ret_sret ? 1 : 0))
            println(io, "  %val_ptr_$(i) = \"jlcs.get_field\"(%args_ptr) {fieldOffset = $(slot_off) : i64} : (!llvm.ptr) -> !llvm.ptr")

            if load.address
                push!(call_args, "%val_ptr_$(i)")   # the slot IS the temporary's address
                continue
            end

            if !isnothing(raii_specs[i])
                # Non-trivial by-value param: the temporary is copy-constructed
                # inside the jlcs.scope (emitted at the call site below); here we
                # only record the source pointer. The callee receives %raii_tmp_i.
                push!(call_args, "%raii_tmp_$(i)")
                continue
            end

            if is_packed_struct
                # Emit jlcs.marshal_arg op — the MLIR lowering pass handles the field-by-field reconstruction.
                llvm_t = mlir_t  # Already the LLVM packed type

                # Where each member sits in the JULIA value behind the slot. The
                # wrapper emits every struct at its C layout — fields proven to
                # land on the DWARF offsets, or a byte blob when they cannot
                # (GeneratorCpp `_prove_julia_layout`) — so those are the DWARF
                # offsets. `get_julia_offsets` guessed them from `min(size, 8)`
                # alignment, which put a packed `{char; int}`'s int at 4 and a
                # `char data[3]` member at 3.
                offsets = _dwarf_member_offsets(struct_info)
                members = get(struct_info, "members", [])
                # The member types are the packed body's own, element for
                # element: the lowering inserts member i of the Julia value
                # into field i of that body. Spelled from the C types instead,
                # a record, an enum or an array of records was read as a struct
                # where the body holds its bytes, the `insertvalue` did not
                # type-check, and the module failed to translate to LLVM IR,
                # taking every thunk in the library with it (abi_fuzz X3).
                body = match(r"^!llvm\.struct<packed \((.*)\)\s*>$", llvm_t)
                body_types = body === nothing ? String[] : StructGen._split_type_list(body.captures[1])
                member_types_strs = length(body_types) == length(members) ? body_types :
                    [StructGen._member_mlir_type(String(get(m, "c_type", "void*")), structs) for m in members]

                member_types_attr = "[" * join(member_types_strs, ", ") * "]"
                offsets_attr = "[" * join(["$(o) : i64" for o in offsets], ", ") * "]"

                println(io, "  %packed_$(i) = jlcs.marshal_arg %val_ptr_$(i) { memberTypes = $(member_types_attr), juliaOffsets = $(offsets_attr) } : (!llvm.ptr) -> $(llvm_t)")
                arg_value_name = "%packed_$(i)"
            else
                println(io, "  %val_$(i) = llvm.load %val_ptr_$(i) : !llvm.ptr -> $(mlir_t)")
                arg_value_name = "%val_$(i)"
                ext = get(load, :ext, nothing)
                if ext !== nothing
                    println(io, "  %ext_$(i) = llvm.$(ext) %val_$(i) : $(mlir_t) to i32")
                    arg_value_name = "%ext_$(i)"
                end
            end

            push!(call_args, arg_value_name)
        end

        # The hidden return pointer is the first argument (declared above).
        # The hidden return pointer of a pass-by-reference record. On x86-64 a
        # plain first pointer lands where the convention wants it (RDI, RCX);
        # AAPCS64 wants it in x8, the indirect result register, which only an
        # `sret` attribute on the call reaches, so the statement names the slot
        # (`aapcs64_sret_statement`; Ticket came back as garbage on the first
        # arm64 run, 2026-11-09).
        ret_sret && (pushfirst!(call_args, "%sret_slot");
                     pushfirst!(arg_facts, abi === :aapcs64 ?
                         aapcs64_sret_statement(ret_key, structs;
                                                bytes = ret_key === nothing ? _record_abi_bytes(ret_c_type, record_abi) : nothing) :
                         ""))

        # The call's attributes: the callee, and the class of every record it
        # passes or returns by value under the convention generated for
        # (`sysv_args`, one entry per operand, and `sysv_ret`; `aapcs64_args`
        # and `aapcs64_ret` for AAPCS64), which `buildCallShape` reads instead
        # of the record's body. A call with no record crossing states nothing,
        # so its IR is what it always was.
        call_attrs = "callee = @$(mangled)"
        any(!isempty, arg_facts) &&
            (call_attrs *= ", $args_attr = [" * join(("\"$f\"" for f in arg_facts), ", ") * "]")
        isempty(ret_fact) || (call_attrs *= ", $ret_attr = \"$ret_fact\"")

        # Determine whether to use jlcs.try_call (exception-safe) or jlcs.ffe_call
        # Per-function noexcept: if the function is marked noexcept, use ffe_call even when may_throw is set
        func_is_noexcept = get(func, "is_noexcept", false)
        use_try_call = may_throw && !func_is_noexcept
        call_op = use_try_call ? "jlcs.try_call" : "jlcs.ffe_call"

        # Virtual dispatch: methods with vtable coordinates get a jlcs.vcall
        # (read vptr → index slot → indirect call) so OVERRIDES are honored —
        # a direct symbol call is `p->Class::method()` static semantics. The
        # vcall lowering does no sret/packed ABI coercion, so only
        # scalar/pointer signatures are eligible; struct-shaped ones keep the
        # direct-call path (rare for virtual methods). may_throw on the op
        # picks the invoke+landing-pad lowering (same sentinel-continue EH
        # model as try_call).
        vc = get(vcall_info, mangled, nothing)
        use_vcall = vc !== nothing && vcall_ok
        if use_vcall
            vcall_attrs = "class_name = @$(vc.class), vtable_offset = $(vc.vtable_offset) : i64, " *
                          "slot = $(vc.slot) : i64, this_offset = 0 : i64"
            use_try_call && (vcall_attrs *= ", may_throw")
        end

        # Destructor thunks: jlcs.dtor_call encodes exactly this shape — one
        # object pointer in, void out — so the ABI coercion ffe_call/try_call
        # carry has nothing to do, and the op states in the IR what the symbol
        # name only implies. Destructor-ness is tested the same way both other
        # readers of this metadata test it (`~` in the demangled name,
        # GeneratorCpp.jl:125, JLCSIRGenerator._collect_class_raii).
        #
        # The ARITY GATE IS LOAD-BEARING, not defensive: under Itanium a
        # base-object destructor (D2) of a class with virtual bases takes a
        # second VTT argument — vi_test has three (`_ZN4LeftD2Ev(this, vtt)`)
        # — and dtor_call has no operand to carry it. Those keep the
        # ffe_call/try_call path; emitting dtor_call for them would drop the
        # VTT silently. Same reason the gate is on the FINAL call_args, after
        # `this` synthesis, rather than on the DWARF parameter list.
        #
        # may_throw comes from the same `may_throw && !is_noexcept` rule that
        # picks try_call over ffe_call, so a thunk moving onto this op keeps
        # the landing pad it had. (DWARF marks none of these noexcept, so in
        # practice C++ destructor thunks land on the EH path.)
        is_destructor = occursin("~", String(get(func, "demangled", "")))
        use_dtor_call = is_destructor && !has_raii && !use_vcall && !ret_sret &&
                        func_ret == "" && length(call_args) == 1 &&
                        length(arg_types) == 1 && arg_types[1] == "!llvm.ptr"
        dtor_attrs = use_try_call ? " { may_throw }" : ""

        # Call using jlcs.ffe_call or jlcs.try_call (via Dialect)
        if has_raii
            # Scope-RAII: construct the temporaries, call inside the scope,
            # destructors fire in reverse order at scope exit. try_call converts
            # C++ exceptions to sentinel-return-and-continue, so the normal path
            # (where the scope emits dtors) is the only path — coverage is total.
            raii_idx = [i for i in 1:length(params) if !isnothing(raii_specs[i])]
            tmp_list = join(["%raii_tmp_$(i)" for i in raii_idx], ", ")
            tmp_types = join(fill("!llvm.ptr", length(raii_idx)), ", ")
            # managed_ptrs and dtors are co-generated from the same index list —
            # the arity invariant the (still unverified) op relies on
            dtor_list = join(["@$(raii_specs[i].dtor)" for i in raii_idx], ", ")

            println(io, "  jlcs.scope($(tmp_list) : $(tmp_types)) dtors([$(dtor_list)]) {")
            for i in raii_idx
                spec = raii_specs[i]
                lifetime_callees[spec.dtor] = 1
                if spec.how == "bits"
                    # The copy is trivial (`value_temporary`): the bytes are the copy.
                    println(io, "    %raii_blob_$(i) = llvm.load %val_ptr_$(i) : !llvm.ptr -> !llvm.array<$(spec.size) x i8>")
                    println(io, "    llvm.store %raii_blob_$(i), %raii_tmp_$(i) : !llvm.array<$(spec.size) x i8>, !llvm.ptr")
                else
                    # The copy constructor, or the move constructor of a class
                    # C++ cannot copy: both take the temporary and the
                    # argument's storage, which a move leaves moved-from.
                    println(io, "    jlcs.ctor_call @$(spec.ctor)(%raii_tmp_$(i), %val_ptr_$(i)) : (!llvm.ptr, !llvm.ptr) -> ()")
                    lifetime_callees[spec.ctor] = 2
                end
            end
            if func_ret == ""
                if callee_discard_ret == ""
                    println(io, "    $(call_op) $(join(call_args, ", ")) { $(call_attrs) } : ($(join(arg_types, ", "))) -> ()")
                else
                    println(io, "    %discard_ret = $(call_op) $(join(call_args, ", ")) { $(call_attrs) } : ($(join(arg_types, ", "))) -> $(callee_discard_ret)")
                end
            else
                inner_ret = is_packed_ret ? ret_packed_type : func_ret
                println(io, "    %raii_ret = $(call_op) $(join(call_args, ", ")) { $(call_attrs) } : ($(join(arg_types, ", "))) -> $(inner_ret)")
                println(io, "    llvm.store %raii_ret, %raii_retslot : $(inner_ret), !llvm.ptr")
            end
            println(io, "    jlcs.yield")
            println(io, "  }")
            if func_ret == ""
                emit_void_epilogue()
            elseif is_packed_ret
                println(io, "  %ret_packed = llvm.load %raii_retslot : !llvm.ptr -> $(ret_packed_type)")
                println(io, "  %ret_aligned = jlcs.marshal_ret %ret_packed { numMembers = $(ret_num_members) : i64 } : ($(ret_packed_type)) -> $(ret_aligned_type)")
                println(io, "  return %ret_aligned : $(ret_aligned_type)")
            else
                println(io, "  %ret_val = llvm.load %raii_retslot : !llvm.ptr -> $(func_ret)")
                println(io, "  return %ret_val : $(func_ret)")
            end
        elseif func_ret == ""
             # Void return
             if use_vcall
                 println(io, "  \"jlcs.vcall\"($(join(call_args, ", "))) { $(vcall_attrs) } : ($(join(arg_types, ", "))) -> ()")
             elseif use_dtor_call
                 println(io, "  jlcs.dtor_call @$(mangled)($(call_args[1]))$(dtor_attrs) : (!llvm.ptr) -> ()")
             else
                 if callee_discard_ret == ""
                     println(io, "  $(call_op) $(join(call_args, ", ")) { $(call_attrs) } : ($(join(arg_types, ", "))) -> ()")
                 else
                     println(io, "  %discard_ret = $(call_op) $(join(call_args, ", ")) { $(call_attrs) } : ($(join(arg_types, ", "))) -> $(callee_discard_ret)")
                 end
             end
             emit_void_epilogue()
        elseif is_packed_ret
             # Packed struct return: call returns packed type, marshal to aligned for Julia
             println(io, "  %ret_packed = $(call_op) $(join(call_args, ", ")) { $(call_attrs) } : ($(join(arg_types, ", "))) -> $(ret_packed_type)")
             println(io, "  %ret_aligned = jlcs.marshal_ret %ret_packed { numMembers = $(ret_num_members) : i64 } : ($(ret_packed_type)) -> $(ret_aligned_type)")
             println(io, "  return %ret_aligned : $(ret_aligned_type)")
        else
             # Value return
             if use_vcall
                 println(io, "  %ret_val = \"jlcs.vcall\"($(join(call_args, ", "))) { $(vcall_attrs) } : ($(join(arg_types, ", "))) -> $(func_ret)")
             else
                 println(io, "  %ret_val = $(call_op) $(join(call_args, ", ")) { $(call_attrs) } : ($(join(arg_types, ", "))) -> $(func_ret)")
             end
             println(io, "  return %ret_val : $(func_ret)")
        end

        println(io, "}")
        println(io, "")
    end

    # The constructors and destructors of by-value temporaries that nothing
    # above declared (a thunk of its own declares its callee): the complete
    # constructor takes the object and its source, the destructor the object.
    undeclared = sort!([s for s in keys(lifetime_callees) if !(s in declared)])
    if !isempty(undeclared)
        println(io, "// Constructors and destructors of by-value temporaries")
        for sym in undeclared
            println(io, "func.func private @$(sym)($(join(fill("!llvm.ptr", lifetime_callees[sym]), ", "))) ")
        end
        println(io, "")
    end

    return String(take!(io))
end

end
