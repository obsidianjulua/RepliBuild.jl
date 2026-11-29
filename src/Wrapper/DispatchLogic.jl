# =============================================================================
# Dispatch logic — Per-function tier routing decisions
# =============================================================================
# Separated from Utils.jl because is_ccall_safe() depends on
# is_stl_container_type() (defined in Cpp/TypesCpp.jl), which is included
# later in the load order.  is_c_lto_safe() has no such dependency but lives
# here to keep all dispatch decisions in one file.

"""
    _is_enum_type(type_name, dwarf_structs) -> Bool

Check if a type name corresponds to an enum in DWARF metadata.
Enums are stored with `__enum__` prefix (e.g. `__enum__MathOp`).
Enums are integers at the ABI level — always safe for ccall.
"""
function _is_enum_type(type_name::AbstractString, dwarf_structs)::Bool
    return haskey(dwarf_structs, "__enum__$(type_name)")
end

# =============================================================================
# is_c_lto_safe() — C-specific dispatch gate
# =============================================================================

"""
    is_c_lto_safe(func_info, dwarf_structs)::Bool

Determine if a C function can be dispatched via direct ccall/llvmcall.
Returns false only when the **return type** is:

- A record whose layout is not natural (`_record_natural_layout`: packed,
  `#pragma pack`, an explicit alignment, a bitfield or union inside, or a
  member type it cannot measure)
- A union by value

Such a return is a candidate for GeneratorC's explicit-sret branch, which
decides per target where C returns it (`_c_explicit_sret`), and is never a
Tier 1 slice candidate.

C has no templates, vtables, STL, or inheritance — the only ABI hazards
are packed struct returns and union returns where ccall's return convention
doesn't match the actual layout.

By-value parameters are not decided here: GeneratorC's blob guards check them.
"""
function is_c_lto_safe(func_info, dwarf_structs)::Bool
    ret_type = String(get(func_info["return_type"], "c_type", ""))

    # Void, pointer, primitive returns — always safe
    if ret_type == "void" || contains(ret_type, "*") || _is_primitive_type(ret_type)
        return true
    end

    # Enum returns are integers at the ABI level — safe
    cleaned_ret = strip(replace(ret_type, r"\bconst\b" => ""))
    if _is_enum_type(cleaned_ret, dwarf_structs)
        return true
    end

    # Check struct return safety
    if haskey(dwarf_structs, cleaned_ret)
        s_info = dwarf_structs[cleaned_ret]

        # Union return — ccall can't handle by-value union returns
        if get(s_info, "kind", "struct") == "union"
            return false
        end

        # A record whose layout is not natural (the same question C++'s
        # `_is_struct_unsafe` asks)
        _record_natural_layout(s_info, dwarf_structs) === true || return false
    end

    return true
end

"""
    _is_noexcept(func_info) -> Bool

Check if a function is marked `noexcept` in metadata.
Functions marked noexcept are guaranteed not to throw C++ exceptions,
so they can safely use ccall/llvmcall without exception handling.
"""
function _is_noexcept(func_info)::Bool
    return get(func_info, "is_noexcept", false)
end

"""
    _is_cpp_function(func_info) -> Bool

Check if a function has C++ linkage (Itanium ABI mangled name starting with `_Z`).
C++ functions may throw exceptions unless marked `noexcept`.
An unmangled name says nothing either way: see `_is_nounwind`.
"""
function _is_cpp_function(func_info)::Bool
    mangled = get(func_info, "mangled", "")
    return startswith(mangled, "_Z")
end

"""
    _is_nounwind(func_info) -> Bool

Whether the function's own definition is `nounwind` in the IR the library was
linked from (metadata `nounwind`, recorded by `Compiler._mark_noexcept!` from
`_nounwind_definitions`), so no exception can leave it. `is_noexcept` is that
proof plus a `noexcept` in the sources, and implies it.

This is the question for a function with C linkage in a C++ library.
`extern "C"` changes the name, not the language of the body: `extern "C" int
f(int x) { if (x < 0) throw std::runtime_error("…"); return x; }` throws, and
through a plain `ccall` there is no landing pad, so the process ends in
`std::terminate` (2026-11-17). Metadata without the key (built before it was
recorded, or with no IR to read) proves nothing, and the function takes the
thunk, like any C++ function that may throw.
"""
function _is_nounwind(func_info)::Bool
    return get(func_info, "nounwind", false) === true || _is_noexcept(func_info)
end

"""
    _lacks_debug_info(func_info) -> Bool

Whether no DIE describes this symbol: its return type was not read from DWARF
(`return_type_source == "inferred"`, set by `extract_compilation_metadata` when
neither the symbol nor an exported function sharing its address has one). What the
metadata holds for it then is a guess from its name, which for a C symbol is no
parameters and `Cint`. Both generators emit `_no_debug_info_stub` for it
instead of a call. A function with a DIE and no prototype (K&R `int f()`) has
its return type from DWARF and is not one of these.
"""
_lacks_debug_info(func_info)::Bool = get(func_info, "return_type_source", "") == "inferred"

"""
    _no_debug_info_stub(julia_name, mangled, demangled, metadata, generate_docs) -> String

The chunk both generators emit for a function `_lacks_debug_info` names: a
method taking anything that raises, saying the library has no debug
information for the symbol. Its parameters are unknown, so it has no typed
signature a call could match instead.
"""
function _no_debug_info_stub(julia_name::AbstractString, mangled::AbstractString,
                             demangled::AbstractString, metadata, generate_docs::Bool)::String
    msg = "ABI Safety Trap: cannot call '$julia_name'. The library exports `$mangled` and has no " *
          "debug information for it: no DWARF entry describes that symbol, or an exported function " *
          "at its address, so its parameters and return type are unknown and no call could pass them " *
          "correctly. Compile the file that defines it with `-g`, or keep it out with " *
          "[wrap] exclude_symbols."
    get(metadata, "alias_signatures", false) === true ||
        (msg *= " This metadata was written before an alias took the signature of the function " *
                "it shares an address with: if `$mangled` is one, rebuild the package (delete " *
                ".replibuild_cache/project_hash) and wrap again.")
    doc = generate_docs ? """
    \"\"\"
        $julia_name(args...)

    `$demangled` has no debug information in this library, so its signature is
    unknown. Calling it raises an error.

    # Metadata
    - Mangled symbol: `$mangled`
    \"\"\"
    """ : ""
    return doc * """
    function $julia_name(args...)
        Base.error($(repr(msg)))
    end

    """
end

"""
    _plain_call_refusal(entry, dwarf_structs, record_abi; abi) -> Union{Nothing,String}

What a plain `ccall` passing or returning the metadata `entry` (a parameter or
a return) by value never carries as C++ does, as a phrase naming what the type
is; `nothing` when it is none of these. It looks at one crossing at a time, and
both C++ ccall paths ask it: `is_ccall_safe` sends a function crossing one to
its thunk, and `vararg_crossing_refusals` refuses a variadic function crossing
one, since no thunk makes a variadic call. A new kind of value no plain call
carries goes here, so that both paths see it.

  * A class C++ passes through the address of a temporary (DWARF
    `DW_CC_pass_by_reference`, non-trivial for calls), at any size, and
    returns through a hidden pointer. `ccall` lays a by-value struct out by
    the C rules instead.
  * A name several types share (`FunctionGen.conflicted_within`): the Julia
    struct is one of them, maybe not this function's.
  * An empty class (`:ignore`, `:regpad`): the convention drops or pads it,
    which a ccall of its one-byte Julia type does not (2026-11-14, when every
    defined record gained an entry).
  * A SIMD vector, bare (`crosses_as_vector`) or held by a record at any
    depth (`holds_vector`). C passes a vector by its size (one SSE register on
    SysV, by reference on Win64) and `ccall` passes the tuple of its lanes;
    the same shape read the wrong registers on SysV and faulted on Win64
    (2026-11-01).
  * A 128-bit integer: `ccall` passes an `Int128` as two separate halves,
    which is where C puts one only while both halves get registers
    (`_c_int128_misplaced`); a thunk passes `i128`. `__int128` always took the
    thunk, as an identifier the primitive set below does not hold; `unsigned
    __int128`, which is no identifier, did not.

`abi` is the convention `FunctionGen.by_value_crossing` is asked under; every
answer here is the same on each.
"""
function _plain_call_refusal(entry, dwarf_structs, record_abi;
                             abi::Symbol = host_record_abi())::Union{Nothing,String}
    FG = JLCSIRGenerator.FunctionGen
    s = String(get(entry, "c_type", ""))
    if !(isempty(s) || occursin(r"[*&(\[]", FG._outside_template_args(s)))
        FG.record_passes_by_reference(s, nothing, record_abi) &&
            return "a class C++ passes through the address of a temporary"
        kind = FG.by_value_crossing(s, dwarf_structs, record_abi; abi)[1]
        kind === :conflict && return "a name several types in this library share"
        kind in (:ignore, :regpad) && return "an empty class, which the calling convention drops or pads"
    end
    FG.crosses_as_vector(entry) && return "a SIMD vector"
    v = String(strip(replace(s, r"\bconst\b" => "")))
    v = String(replace(v, r"^(?:struct|union|class|enum)\s+" => ""))
    if !(isempty(v) || occursin(r"[*&(\[]", FG._outside_template_args(v)))
        FG.holds_vector(v, dwarf_structs) && return "a record holding a SIMD vector"
    end
    String(get(entry, "julia_type", "")) in _C_INT128_TYPES &&
        return "a 128-bit integer, which a `ccall` passes as two halves"
    return nothing
end

"""
    vararg_crossing_refusals(func_info, dwarf_structs; record_abi, abi) -> Vector{String}

What a C++ wrapper's variadic call must not pass or return by value, one phrase
per fixed parameter and then the return ("takes `fd` by value (a record)");
empty when every fixed crossing is a scalar, an enum or an address.

A variadic function is called through `[wrap.varargs]`'s `@ccall` and nothing
else (`generate_vararg_wrappers`): the dialect makes no variadic call, so there
is no thunk to fall back on. A non-variadic C++ function crossing any of these
goes to its thunk (`is_ccall_safe`, and GeneratorCpp's `_crosses_small_blob`),
which lays the value out as C++ does. Here each is refused:

  * what `_plain_call_refusal` names, the gate's own reasons, so a new one
    reaches this path too;
  * every other record, union, standard-library container, or type the
    table does not lay out: what the thunk would carry
    (`FunctionGen.by_value_crossing`, `FunctionGen._stl_by_value`).

The second is stricter than the gate. The gate lets a plain call carry a
record only for a `noexcept` function, and only after proving the Julia struct
the generator emitted against the record; the proof does not see a padding
field (`struct fd { float a; double b; }` is emitted with `_pad_0`, whose bytes
`ccall` classes INTEGER where C has SSE). A C++ variadic call that passed
`fd` read its count from the wrong register and ran off its argument list
(2026-11-28). This path makes no proof and refuses every record by value.
The answer is the same on every host (`abi` is passed on for the tests).
"""
function vararg_crossing_refusals(func_info, dwarf_structs; record_abi = Dict{String,Any}(),
                                  abi::Symbol = host_record_abi())::Vector{String}
    FG = JLCSIRGenerator.FunctionGen
    out = String[]
    crossings = Any[(p, false) for p in func_info["parameters"]
                    if String(get(p, "name", "")) != "varargs..."]
    push!(crossings, (func_info["return_type"], true))
    for (entry, is_ret) in crossings
        ct = String(get(entry, "c_type", ""))
        why = _plain_call_refusal(entry, dwarf_structs, record_abi; abi)
        if why === nothing
            t = FG._strip_top_cv(String(replace(FG._strip_top_cv(ct), r"^(?:struct|union|class|enum)\s+" => "")))
            if !(isempty(t) || occursin(r"[*&(\[]", FG._outside_template_args(t)))
                if FG._stl_by_value(t)
                    why = "a standard-library container"
                else
                    kind, key = FG.by_value_crossing(t, dwarf_structs, record_abi; abi, ret = is_ret)
                    if kind === :layout
                        info = get(dwarf_structs, key, nothing)
                        why = (info isa AbstractDict && get(info, "kind", "") == "union") ? "a union" : "a record"
                    elseif kind === :opaque
                        why = "a type this library's debug information does not lay out"
                    elseif !(kind in (:direct, :enum))
                        why = "a record"
                    end
                end
            end
        end
        why === nothing && continue
        push!(out, (is_ret ? "returns `$ct`" : "takes `$ct` by value") * " ($why)")
    end
    return out
end

"""
    _vararg_byvalue_trap_body(julia_name, crossings) -> String

The body of the trap `vararg_crossing_refusals` calls for, under every name the
variadic path defines.
"""
_vararg_byvalue_trap_body(julia_name::AbstractString, crossings::Vector{String}) =
    "    Base.error(" * repr(
        "ABI Safety Trap: cannot call '$julia_name'. It is variadic and $(join(crossings, " and ")). " *
        "A variadic function is called with a plain `ccall`, which passes the Julia type standing " *
        "in for such a value where Julia's own rules put it, which need not be where C++ reads it; the thunk " *
        "that lays the value out as C++ does cannot make a variadic call, so no call is emitted. " *
        "Keep the function out with [wrap] exclude_symbols, or wrap a shim that takes the value " *
        "through a pointer.") * ")\n"

"""
    is_ccall_safe(func_info, dwarf_structs)::Bool

Determine if a function is safe for standard `ccall`.
Returns false (→ route to MLIR Tier 2) if any of:

**Exception safety:**
- C++ function not marked `noexcept` (may throw → needs MLIR try_call)
- C-linkage function whose definition is not proven `nounwind` (`_is_nounwind`)

**Return type:**
- STL container by value
- Template type (contains `<`)
- Not a natural layout (`_record_natural_layout`: packed, a bitfield or union inside, unmeasurable)
- Over-aligned (`_c_record_align` > 8: the record's own, a member's, a nested record's)
- Polymorphic (has vtable)
- Inherits from base class
- Non-POD class with members
- Contains unsafe nested struct member
- Unknown struct not in DWARF (can't verify safety)

**Parameters (by value, not pointer/ref):**
- STL container
- Template type (contains `<`)
- Union
- Not a natural layout
- Overaligned
- Polymorphic / inherits
- Contains unsafe nested member
- Unknown struct not in DWARF
"""
function is_ccall_safe(func_info, dwarf_structs; record_abi=Dict{String,Any}())
    # ── -1. Exception safety: C++ functions that may throw ───────────────
    # Conservative: all C++ functions (mangled _Z* names) may throw unless
    # noexcept. Route to MLIR Tier 2 for exception-safe thunks.
    # A function with C linkage is C++ too here (only GeneratorCpp asks), and
    # reaches ccall only when its definition is proven `nounwind`
    # (`_is_nounwind`).
    if _is_cpp_function(func_info) ? !_is_noexcept(func_info) : !_is_nounwind(func_info)
        return false
    end

    # ── -0.5 to -0.2. What no plain call carries by value ─────────────────
    # A class passed through a temporary's address, a name several types
    # share, an empty class, a SIMD vector or a record holding one, a 128-bit
    # integer: `_plain_call_refusal`, which a C++ wrapper's variadic path
    # asks too (`vararg_crossing_refusals`), so a guard added there reaches
    # both.
    any(e -> _plain_call_refusal(e, dwarf_structs, record_abi) !== nothing,
        Iterators.flatten(((func_info["return_type"],), func_info["parameters"]))) && return false

    # ── 0. STL containers (never ccall-safe by value) ───────────────────
    ret_type_str = String(get(func_info["return_type"], "c_type", ""))
    if is_stl_container_type(ret_type_str)
        return false
    end
    for param in func_info["parameters"]
        c_type = get(param, "c_type", "")
        if contains(c_type, "&") || contains(c_type, "*")
            continue
        end
        if is_stl_container_type(c_type)
            return false
        end
    end

    # ── 1. Return type analysis ─────────────────────────────────────────
    ret_type = ret_type_str

    # Quick exit: pointer, void, or primitive returns are safe
    is_template_ret = occursin('<', ret_type)
    is_primitive_ret = !is_template_ret && _is_primitive_type(ret_type)
    is_pointer_ret = contains(ret_type, "*")
    is_void_ret = ret_type == "void" || strip(replace(ret_type, r"\bconst\b" => "")) == "void"

    if !is_pointer_ret && !is_void_ret && !is_primitive_ret
        # Template return types — always route to MLIR.
        # DWARF may not have the exact specialization.
        if is_template_ret
            return false
        end

        # Enums are integers at the ABI level — always safe
        cleaned_ret = strip(replace(ret_type, r"\bconst\b" => ""))
        if _is_enum_type(cleaned_ret, dwarf_structs)
            # safe, fall through
        elseif haskey(dwarf_structs, cleaned_ret)
            s_info = dwarf_structs[cleaned_ret]

            # Full struct safety check (packed, overaligned, polymorphic, etc.)
            if _is_struct_unsafe(s_info, dwarf_structs)
                return false
            end
        else
            # Return type is a struct name but NOT in DWARF — can't verify safety.
            # If it looks like an identifier (not a known primitive), route to MLIR.
            if occursin(r"^[A-Za-z_][A-Za-z0-9_:]*$", cleaned_ret) && !_is_primitive_type(cleaned_ret)
                return false
            end
        end
    end

    # ── 2. Parameter analysis ───────────────────────────────────────────
    for param in func_info["parameters"]
        c_type = get(param, "c_type", "")

        # Pointers and references are always safe at ABI level
        if contains(c_type, "*") || contains(c_type, "&")
            continue
        end

        # Template parameter by value — always route to MLIR
        if occursin('<', c_type)
            return false
        end

        # Clean const prefix for base type lookup
        base_type = String(strip(replace(c_type, r"\bconst\b" => "")))

        # Enums are integers at the ABI level — always safe
        if _is_enum_type(base_type, dwarf_structs)
            continue
        end

        if haskey(dwarf_structs, base_type)
            s_info = dwarf_structs[base_type]

            # Full struct safety check
            if _is_struct_unsafe(s_info, dwarf_structs)
                return false
            end
        else
            # Unknown struct parameter not in DWARF — can't verify safety
            cleaned = strip(base_type)
            if occursin(r"^[A-Za-z_][A-Za-z0-9_:]*$", cleaned) && !_is_primitive_type(cleaned)
                return false
            end
        end
    end

    return true
end
