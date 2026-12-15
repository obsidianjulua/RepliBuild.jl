# Wrapper/Utils/AotThunks.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# AOT thunks on the wrapper's side: slot names and tables,
# `thunk_manifest.json`, `_assert_aot_thunks_present`.

"""
    _aot_fptr_const_name!(taken, mangled) -> String

Name the wrapper constant holding `mangled`'s resolved AOT thunk address.

Keyed on the MANGLED symbol, never on the Julia name, for the reason
`_slice_const_name!` records: `julia_name` is not injective over `mangled` (the
`replibuild_shim_` strip, the `_+` collapse and the trailing-`_` rstrip each
merge distinct symbols), so a Julia-keyed slot would let two functions share one
address and each call whichever thunk `__init__` happened to resolve last — a
wrong-function call with no error anywhere.

`taken` maps each issued constant to the thunk it resolves, `<mangled>_thunk`
or, for a return built in the caller's buffer, `<mangled>_thunk_inplace`
(`FunctionGen.thunk_symbol`, passed as `thunk`), so sanitizing a character that
is not legal in an identifier cannot reintroduce the collision. The constant's
name comes from the mangled symbol either way.
"""
function _aot_fptr_const_name!(taken::Dict{String,String}, mangled::AbstractString;
                               thunk::AbstractString = "$(mangled)_thunk")
    base = "_FPTR_" * replace(mangled, r"[^A-Za-z0-9_]" => "_")
    name = base
    n = 1
    while get(taken, name, thunk) != thunk
        n += 1
        name = "$(base)_$n"
    end
    taken[name] = thunk
    return name
end

"""
    _aot_thunk_slot_chunk(func_text, taken) -> String

Emit the thunk-address slots plus the `_THUNK_SLOTS` table `__init__` fills.

Derived from the FINAL wrapper text, never from `taken` alone — same discipline
as `_tier1_emit_slices!` and `_dispatch_facts`. `taken` records what the
generator INTENDED to emit, and dedup runs after it: a chunk dropped for
colliding on its dispatch signature would otherwise leave a slot that nothing
reads, and (worse) the reverse drift would be invisible. Scanning the text that
actually ships means the set of slots defined and the set referenced are one
derivation.

A `_FPTR_*` name in the text with no entry in `taken` is generator drift and
raises here, at wrap time, rather than becoming an `UndefVarError` on whichever
call the user makes first.

Always emits the table — empty if there are no thunks — because `__init__`
iterates it unconditionally, and a table that exists only sometimes is a second
thing to keep in sync.
"""
# _aot_thunk_slot_names(func_text, taken) -> Vector{String}
#
# The `_FPTR_*` slots the FINAL wrapper text actually reads, sorted and validated
# against `taken`. Split out so the emitted table and the wrap-time presence check
# (`_assert_aot_thunks_present`) share one derivation — two scans of the same text
# is exactly the drift this whole area exists to prevent.
function _aot_thunk_slot_names(func_text::AbstractString, taken::Dict{String,String})
    referenced = String[]
    seen = Set{String}()
    for m in eachmatch(r"\b(_FPTR_\w+)\b", func_text)
        nm = m.captures[1]
        nm in seen && continue
        push!(seen, nm)
        haskey(taken, nm) || error(
            "Wrapper text references AOT thunk slot `$nm`, which no emission " *
            "site registered. The slot namer and the emission site have drifted " *
            "— see `_aot_fptr_const_name!`.")
        push!(referenced, nm)
    end
    return sort!(referenced)
end

# _aot_thunk_symbol(taken, slot) -> String
#
# The dynamic symbol a slot resolves. One spelling, used by the emitted
# `_THUNK_SLOTS` table AND by the presence check — a second copy of this format
# string is a way for the wrapper to look for a name the check never verified.
_aot_thunk_symbol(taken::Dict{String,String}, slot::AbstractString) =
    "_mlir_ciface_$(taken[slot])"

function _aot_thunk_slot_chunk(func_text::AbstractString, taken::Dict{String,String})
    referenced = _aot_thunk_slot_names(func_text, taken)

    io = IOBuffer()
    print(io, """

    # =============================================================================
    # AOT thunk addresses
    #
    # One slot per thunk, resolved once in `__init__` and read directly at each
    # call site. These are `Ref`s rather than plain `const Ptr`s because a raw
    # pointer cannot be serialized into a precompile image — the address has to be
    # found in the process that is actually going to call it.
    # =============================================================================
    """)
    for nm in referenced
        println(io, "const $nm = Ref{Ptr{Cvoid}}(C_NULL)")
    end
    println(io, "\nconst _THUNK_SLOTS = Tuple{Base.RefValue{Ptr{Cvoid}},String}[")
    for nm in referenced
        println(io, "    ($nm, \"$(_aot_thunk_symbol(taken, nm))\"),")
    end
    println(io, "]")
    return String(take!(io))
end

"""
    _write_thunk_manifest(output_dir, needed)

Record the thunk set wrap decided on, in JIT mode as well as AOT.

`JITManager` reads `thunk_manifest.json` when the wrapper loads, to compile only
the thunks it lists; without one it compiles a thunk for every function in the
metadata. AOT is handed the same set directly by wrap's last stage
(`wrap_library`), so it never waits on this file.
"""
function _write_thunk_manifest(output_dir::AbstractString, needed)
    needed === nothing && return nothing
    mkpath(output_dir)
    open(joinpath(output_dir, "thunk_manifest.json"), "w") do io
        JSON.print(io, Dict{String,Any}("function_thunks" => sort!(collect(needed)),
                                        "version" => 1), 2)
    end
    return nothing
end

"""
    AOTStageFailed(thunks_lib)

Thrown by the C++ generator when the AOT stage it was handed wrote no thunks
library. `wrap_library` catches it and generates the wrapper again with JIT
dispatch.
"""
struct AOTStageFailed <: Exception
    thunks_lib::String
end

Base.showerror(io::IO, e::AOTStageFailed) =
    print(io, "AOTStageFailed: the AOT stage did not write ", e.thunks_lib)

"""
    _assert_aot_thunks_present(func_text, taken, thunks_lib_path)

Refuse to ship a wrapper that binds AOT thunks the thunks library does not
define.

A slot that resolves to `C_NULL` raises on whichever call the user makes first,
so the library is asked what it defines before the call sites ship. The slots
come from the final text, and the library is the one wrap's AOT stage has just
compiled from this wrapper's own thunk set.

While AOT ran at build, the set was derived twice: by AOT, from a guess or the
manifest an earlier wrap left, and by wrap. A header-inline method that only
became a symbol because some later TU emitted it could be in wrap's set and not
in AOT's. Reported by Clipper2 2.0.1 — 7 of 12 thunk sites missing, the set
growing 1 → 7 when an export TU instantiated more header-inline methods
(`packages/clipper2/GENERATOR-aot-thunk-gap.md`). Now a missing symbol means
the MLIR generator was given it and emitted no thunk.
"""
function _assert_aot_thunks_present(func_text::AbstractString,
                                    taken::Dict{String,String},
                                    thunks_lib_path::AbstractString)
    slots = _aot_thunk_slot_names(func_text, taken)
    isempty(slots) && return nothing

    if isempty(thunks_lib_path) || !isfile(thunks_lib_path)
        error("""
        Wrapper binds $(length(slots)) AOT thunk(s) but the thunks library is missing:
          $(isempty(thunks_lib_path) ? "<no path>" : thunks_lib_path)
        Every `invoke_aot_ptr` call site would raise. wrap() compiles that
        library when `[compile] aot_thunks = true`; turn it off and the generator
        emits the JIT dispatch path instead.""")
    end

    # What the thunks library actually offers. `nm -D` asks ELF's dynamic
    # symbol table; on PE that is an error rather than an empty answer, so this
    # refused to emit ANY wrapper carrying AOT thunks on Windows — the check
    # that exists to catch an unresolved slot could not run at all.
    #
    # The export directory is the same question on PE, and a sharper one than
    # nm: it is exactly what the loader resolves against at the call site.
    defined = _pe_exported_names(thunks_lib_path)
    if defined === nothing
        (out, code) = BuildBridge.execute("nm", ["-D", "--defined-only", thunks_lib_path])
        code == 0 || error("""
        Cannot verify AOT thunks: `nm -D --defined-only $thunks_lib_path` exited $code.
        Refusing to emit a wrapper whose thunk bindings are unverified — an unresolved
        slot is a hard error at the call site, not a fallback.
        $out""")

        defined = _nm_dynamic_names(out)
    end

    missing_syms = [(nm, _aot_thunk_symbol(taken, nm))
                    for nm in slots if !(_aot_thunk_symbol(taken, nm) in defined)]
    isempty(missing_syms) && return nothing

    listed = join(("  $sym" for (_, sym) in missing_syms), "\n")
    error("""
    AOT thunks library is missing $(length(missing_syms)) of $(length(slots)) symbol(s)
    the wrapper binds:
    $listed

    Library: $thunks_lib_path

    These would resolve to C_NULL and raise on first call. The library was
    compiled from this wrapper's own thunk set, so the MLIR generator was asked
    for these thunks and did not emit them. Check that the symbols exist in the
    main library, or set `[compile] aot_thunks = false` to take the JIT dispatch
    path.""")
end
