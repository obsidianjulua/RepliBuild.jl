# =============================================================================
# Tier 1 — `Base.llvmcall` over per-function bitcode slices (C generator only)
# =============================================================================
#
# EVERYTHING llvmcall-shaped in the C wrapper generator lives in this file, and
# nothing else in `src/Wrapper/C/` knows how a slice is cut, named, pre-flighted
# or emitted. That isolation is the point: Tier 1 is an EXPERIMENTAL side
# project inside RepliBuild — it ships, it works, it is **not** a supported
# tier, and it is not load-bearing. `[wrap.tier1] enable` defaults to false and
# every Hub config leaves it off, so on a default build not one line of this
# file runs.
#
# Split out of GeneratorC.jl (was lines 317-677) on 2026-08-22 for two reasons:
#
#   * DEVELOPMENT — the experimental tier is worked on and broken independently
#     of the generator it hangs off. One file to read, one file to revert.
#   * GATING — with the emission surface in one place, "the toggle is off"
#     means a single guarded call rather than a rule scattered across the
#     generator. Before this, a tier1-off wrapper still carried the whole
#     llvmcall registry: `TIER1_FUNCTIONS` (empty), `TIER1_DECLARES` (empty),
#     an unreachable `_slice_symbols_resolve`, and a 14-line comment block
#     explaining a mechanism the file did not use. See `_tier1_registry_chunk`.
#
# THE DOCTRINE, which every function here obeys: llvmcall is a passenger tier,
# never the driver. Every doubt — output mode, a missing slice file, an
# unresolvable declare, a refused or hazardous slice, a Slicer that threw —
# resolves to the `ccall` body, which is always correct. That is why the
# emitted kernels read as though they distrust their own slices; they do.
#
# Related: `src/IRGen/Slicer.jl` cuts the slices; `Wrapper/Utils/ModuleText.jl`
# `_slice_declared_symbols` reads a slice's declares back off the shipped `.ll`.

"""
    _symbol_resolves_via(handle, sym) -> Bool

Whether `dlsym` finds `sym` through `handle`. A `C_NULL` handle is
`RTLD_DEFAULT` — the whole process — which is what ORC searches when it links
a slice at `llvmcall` time. A real handle scopes the lookup to that library
and its `DT_NEEDED` chain.
"""
function _symbol_resolves_via(handle::Ptr{Cvoid}, sym::AbstractString)
    # `dlsym` is a POSIX libdl export. Windows has no such symbol in the
    # process, so the raw ccall raised `could not load symbol "dlsym"` rather
    # than answering — which took the whole pre-flight down on the one platform
    # whose answer differs from the caller's assumption. Libdl is the portable
    # spelling of the same lookup.
    if handle != C_NULL
        return Libdl.dlsym(handle, sym; throw_error = false) !== nothing
    end

    # A null handle is RTLD_DEFAULT: every globally-loaded library in this
    # process. Windows has no RTLD_DEFAULT — GetProcAddress always takes a
    # module — so the loaded-module list stands in for it. Only the `stray`
    # diagnostic below uses this arm, and only for symbols already known to be
    # missing, so walking the list costs nothing in the common path.
    @static if Sys.iswindows()
        for m in Libdl.dllist()
            h = Libdl.dlopen(m, Libdl.RTLD_LAZY; throw_error = false)
            h === nothing && continue
            Libdl.dlsym(h, sym; throw_error = false) === nothing || return true
        end
        return false
    else
        return ccall(:dlsym, Ptr{Cvoid}, (Ptr{Cvoid}, Cstring), C_NULL, sym) != C_NULL
    end
end

"""
    _lto_unresolved_symbols(lto_ll, lib_path) -> Vector{String}

Symbols the monolithic LTO module `declare`s that nothing reachable from
`lib_path` can supply. Empty ⇒ the module is safe to hand to `Base.llvmcall`.

Monolithic LTO embeds the WHOLE post-LTO module in the wrapper and llvmcall's
it, so every symbol that module declares has to resolve in the consumer's
process the first time a function referencing it is materialised. On ELF they
do: the C runtime is a shared libc, its symbols are in the process, and this
question never had to be asked.

PE does not work that way. mingw links its C runtime statically into every DLL,
so a helper like `snprintf` is a defined symbol in the binary's COFF table and
absent from its export directory — nothing in the process can hand ORC an
address for it. ORC then prints

    JIT session error: Symbols not found: [ snprintf ]

and DEADLOCKS rather than raising, which is why this must be answered before
the wrapper is written and not discovered at the call site.

`_tier1_preflight!` asks exactly this question for per-function slices. The
monolithic path never had an equivalent.

A library that cannot be opened answers nothing, so every declaration comes
back unresolved and the module is refused, with a warning that says the
library could not be opened. A module
that declares nothing is never opened and stays accepted.
"""
function _lto_unresolved_symbols(lto_ll::String, lib_path::String)::Vector{String}
    isfile(lto_ll) || return String[]

    declared = Set{String}()
    for line in eachline(lto_ll)
        startswith(line, "declare") || continue
        m = match(r"@\"?([A-Za-z0-9_.\$]+)\"?\s*\(", line)
        m === nothing && continue
        name = String(m.captures[1])
        # Intrinsics are lowered by the backend and never looked up.
        startswith(name, "llvm.") && continue
        push!(declared, name)
    end
    isempty(declared) && return String[]

    # RTLD_LOCAL and closed again: the same reasoning as _tier1_preflight!.
    # Loading it globally would leak this library's exports into every later
    # wrap in the session and verify the next package against symbols its
    # consumer will not have.
    # A library that cannot be opened leaves every declaration unverified, and
    # an unverified declaration is an unresolved one: the module is refused, as
    # `_tier1_preflight!` refuses every slice of a library it cannot open.
    # Answering "nothing unresolved" here handed the whole module to llvmcall
    # on faith, on exactly the hosts where a declaration can fail to bind.
    handle = try
        Libdl.dlopen(lib_path, Libdl.RTLD_NOW | Libdl.RTLD_LOCAL)
    catch e
        @warn "Monolithic LTO: cannot dlopen '$(basename(lib_path))' to check what its " *
              "LTO module declares, so none of its $(length(declared)) declaration(s) can " *
              "be verified and all are treated as unresolved." exception=(e, catch_backtrace())
        return sort!(collect(declared))
    end
    try
        return sort!(filter(s -> !_symbol_resolves_via(handle, s), collect(declared)))
    finally
        try
            Libdl.dlclose(handle)
        catch
        end
    end
end

"""
    _slice_path_expr(mangled) -> String

The Julia source expression a generated wrapper uses to locate `mangled`'s slice.
Emitted twice per Tier-1 function — once for the `read` that feeds `llvmcall`,
once for the `include_dependency` that makes the file a precompile dependency —
so both must be built from here rather than written out twice.
"""
_slice_path_expr(mangled::AbstractString) =
    "joinpath(@__DIR__, \"slices\", \"$(Slicer.slice_file_stem(mangled)).ll\")"

"""
    _slice_const_name!(taken, mangled) -> String

Name the wrapper constant that holds the path to `mangled`'s slice.

Keyed on the MANGLED symbol, never on the Julia name. `julia_name` is not
injective over `mangled` — the `replibuild_shim_` strip, the `_+` collapse and
the trailing-`_` rstrip each merge distinct symbols — so a Julia-keyed const
silently rebinds one function to another function's slice module. `Base.llvmcall`
resolves the const at codegen, i.e. on the FIRST CALL, so the loser fails long
after wrap time: `luaL_checkversion_` and `replibuild_shim_luaL_checkversion`
both produced `_SLICE_luaL_checkversion`, and the three-argument method died
with "Module IR does not contain specified entry function".

`taken` maps each issued constant to the symbol that owns it, so the sanitizer
(a mangled name may carry characters that are not legal in an identifier)
cannot reintroduce the very collision this exists to remove.
"""
function _slice_const_name!(taken::Dict{String,String}, mangled::AbstractString)
    base = "_SLICE_" * replace(mangled, r"[^A-Za-z0-9_]" => "_")
    name = base
    n = 1
    while get(taken, name, mangled) != mangled
        n += 1
        name = "$(base)_$n"
    end
    taken[name] = mangled
    return name
end

"""
    _tier1_kernel_name(slice_const) -> String

Kernel function name for a Tier-1 call site, derived from the slice-path
constant so it inherits `_slice_const_name!`'s mangled-symbol keying and
collision suffixes — two symbols can no more share a kernel than a const.
"""
_tier1_kernel_name(slice_const::AbstractString) =
    replace(slice_const, r"^_SLICE_" => "_TIER1_")

"""
    _tier1_kernel_chunk(slice_const, kernel, mangled, ret_type, param_types, arg_names) -> String

Emit the per-function Tier-1 kernel: a `@generated` function that decides
ccall vs llvmcall ONCE, at generation time. llvmcall is opportunistic — a
passenger tier, never the driver — so every doubt resolves to the ccall body:

  - **output mode** (`jl_generating_output`): emitting a sliced llvmcall inside
    a precompile worker deadlocks the JIT engine lock whenever a `declare`
    binds a dlopened library's symbol (2026-07-31; an untaken top-level branch
    reaches it through inference alone). The ccall body precompiles clean, and
    a runtime first call regenerates to the slice.
  - **missing slice file**: a wrapper vendored or relocated without `slices/`
    stays a working ccall wrapper instead of failing at load or call time.
  - **another libLLVM major** (`TIER1_LIBLLVM_MAJOR`): a slice is IR text for
    the LLVM that printed it, and newer IR does not parse in an older LLVM
    (`icmp samesign` is LLVM 20; Julia 1.12 is LLVM 18). A wrapper built under
    one Julia and loaded under another failed at the first call with "Failed to
    parse LLVM assembly"; now it keeps its ccall bodies until a rebuild under
    that Julia brings the slices back.

The slice is read at GENERATION time (first call), so module load does no
slice I/O, uncalled functions keep nothing resident, and the `.ji` no longer
stores a second copy of IR that already ships as `.ll` files. The
`include_dependency` (content-tracked on 1.11+) still invalidates the cache
when a present slice changes; it is skipped when the file is absent so a
slice-less wrapper can still precompile.
"""
function _tier1_kernel_chunk(slice_const::String, kernel::String, mangled::String,
                             ret_type::String, param_types::Vector{String},
                             arg_names::Vector{String})
    sig = join(("$n::$t" for (n, t) in zip(arg_names, param_types)), ", ")
    tuple_types = join(param_types, ", ")
    ccall_types = isempty(param_types) ? "()" : "(" * tuple_types * ",)"
    arg_tail = isempty(arg_names) ? "" : ", " * join(arg_names, ", ")
    return """
    const $slice_const = $(_slice_path_expr(mangled))
    isfile($slice_const) && include_dependency($slice_const)

    @generated function $kernel($sig)
        if ccall(:jl_generating_output, Cint, ()) == 1 || !isfile($slice_const) ||
           Base.libllvm_version.major != TIER1_LIBLLVM_MAJOR ||
           !_slice_symbols_resolve(get(TIER1_DECLARES, "$mangled", String[]))
            return :(ccall((:$mangled, LIBRARY_PATH), $ret_type, $ccall_types$arg_tail))
        end
        ir = read($slice_const, String)
        return :(Base.llvmcall((\$ir, "$mangled"), $ret_type, Tuple{$tuple_types}$arg_tail))
    end
    """
end

"""
    _tier1_preflight!(accepted, results, lib_path) -> Dict{String,Vector{String}}

Pre-flight every accepted slice's binding contract: each name the slice binds
by `declare` must be supplied by the `.so` itself or its `DT_NEEDED` chain.
Functions with a miss are deleted from `accepted` and returned in the
`function => missing symbols` map.

This asks whether the library HAS each name, not whether the process will pick
the library's copy: ORC resolves a `declare` process-wide, and a library loaded
earlier (Julia's own libz, for a zlib wrapper) wins a public name. That is why
the Slicer declares the library's own symbols by their `__rb_` alias
(`Slicer._claim_rb_aliases!`), a name only this library carries; a hit here on
one of those is the library's copy, and nothing else can answer to it.

This exists because an unresolved slice declaration does NOT surface as a
catchable error: ORC blocks on the pending symbol and the JIT deadlocks on the
first call ("Symbols not found"), with no stack to read. Checking the same
lookup up-front converts that whole class into a clean Tier-3 fallback plus a
warning naming the symbol — the discipline the macro-shim collision guard uses.

A `.so` that cannot be loaded at all leaves every slice unverified, so Tier 1
is disabled wholesale rather than shipped on faith.
"""
function _tier1_preflight!(accepted::Set{String}, results, lib_path::String)
    unresolved = Dict{String,Vector{String}}()
    strays = Dict{String,Vector{String}}()

    # RTLD_LOCAL, and closed again below. The check resolves through the
    # HANDLE, so the library never needs to enter the global namespace — and
    # must not. `dlsym(RTLD_DEFAULT, …)` searches every globally-loaded
    # library in THIS process, so an RTLD_GLOBAL load that is never closed
    # leaks its symbols into every later wrap in the same session: wrapping B
    # after A verified B's slices against A's exports too, and re-wrapping
    # after an edit verified against the previous `.so`. Those symbols do not
    # exist in the consumer's process, so the slice shipped and deadlocked the
    # JIT there — precisely the class this pre-flight exists to prevent.
    handle = try
        Libdl.dlopen(lib_path, Libdl.RTLD_NOW | Libdl.RTLD_LOCAL)
    catch e
        @warn "Tier 1: cannot dlopen '$(basename(lib_path))' to pre-flight slice " *
              "symbols, so no slice can be verified — Tier 1 disabled for this " *
              "wrap (all functions dispatch via ccall)." exception=(e, catch_backtrace())
        empty!(accepted)
        return unresolved
    end

    try
        for name in sort!(collect(accepted))
            # Scoped to the library and its DT_NEEDED chain — what a consumer
            # gets when the wrapper's __init__ dlopens the `.so` RTLD_GLOBAL.
            # Strictly narrower than ORC's process-wide lookup, so a miss can
            # only over-demote (safe), never wrongly accept.
            missing_syms = filter(s -> !_symbol_resolves_via(handle, s),
                                  results[name].declares)
            isempty(missing_syms) && continue
            delete!(accepted, name)
            unresolved[name] = missing_syms
            # A symbol the library cannot supply but this process can is the
            # contamination signature — worth naming, because "missing" and
            # "only here because something else is loaded" have very different
            # fixes.
            stray = filter(s -> _symbol_resolves_via(C_NULL, s), missing_syms)
            isempty(stray) || (strays[name] = stray)
        end
    finally
        try
            Libdl.dlclose(handle)
        catch
        end
    end

    if !isempty(unresolved)
        detail = join(("$fn → " * join(syms, ", ") for (fn, syms) in sort!(collect(unresolved))),
                      "\n    ")
        @warn """
        Tier 1: $(length(unresolved)) function(s) demoted to ccall — their slices
        `declare` symbols that '$(basename(lib_path))' and its dependencies do not
        supply. Each would have deadlocked the JIT on first call instead of
        erroring. A miss here means static promotion did not export something the
        slice reached: check `promoted_symbols` and `exported_aliases` in
        compilation_metadata.json and `[link] promote_statics`.
            $detail
        """
    end
    if !isempty(strays)
        detail = join(("$fn → " * join(syms, ", ") for (fn, syms) in sort!(collect(strays))),
                      "\n    ")
        @warn """
        Tier 1: some of those symbols DO resolve in this build process but are not
        supplied by the library — they come from something else loaded here (an
        earlier wrap in this session, or the host). A consumer loading only
        '$(basename(lib_path))' would not find them, so they are treated as missing.
            $detail
        """
    end
    return unresolved
end

"""
    _setjmp_slices_safe(; windows = Sys.iswindows()) -> Bool

Whether a slice that calls `setjmp` may run through `llvmcall` on this host. Not
on Windows, where a `longjmp` back into the JIT'd slice frame ends the process.

Julia JITs ELF objects there and registers each function's unwind info for
exactly `[start, end)`. mingw's `setjmp` hands the C runtime a frame, which makes
`longjmp` an SEH unwind (`RtlUnwindEx`) that has to walk back to that frame. A
slice whose last instruction is a call to a noreturn function returns to its own
end, where there is no unwind info — `if (b == 0) longjmp(env, 1);` compiles to
exactly that — and the unwind stops with STATUS_BAD_STACK (0xC0000028). The COFF
build of the same function pads the call with an `int3`, which is why a `ccall`
of it works. Either rewrite of the slice would fix it (a null frame argument to
`_setjmp`, or a trap after the call); neither is done.

`windows` lets both answers be driven on any host.
"""
_setjmp_slices_safe(; windows::Bool = Sys.iswindows()) = !windows

"""
    _tier1_allowed_hazards(allow_setjmp; windows = Sys.iswindows()) -> Set{Symbol}

The Slicer hazards a slice may carry and still reach `llvmcall`.
`:varargs_callee` (calling printf through a `declare` is fine) and `:noinline`
(correct, just not spliced) always may. `:setjmp_family` may when
`[wrap.tier1] allow_setjmp = true` and `_setjmp_slices_safe`. On Windows the
knob is ignored, with a warning that says why.
"""
function _tier1_allowed_hazards(allow_setjmp::Bool; windows::Bool = Sys.iswindows())
    allowed = Set{Symbol}([:varargs_callee, :noinline])
    allow_setjmp || return allowed
    if _setjmp_slices_safe(; windows)
        push!(allowed, :setjmp_family)
    else
        @warn "Tier 1: `[wrap.tier1] allow_setjmp` is ignored on Windows, so " *
              "functions that call setjmp stay on ccall. A longjmp back into a " *
              "JIT'd slice frame ends the process there (STATUS_BAD_STACK): " *
              "Julia's JIT gives each function unwind info for exactly its own " *
              "code, and a slice that ends in a call to longjmp returns past it."
    end
    return allowed
end

"""
    _tier1_slice_prepass(config, functions, dwarf_structs, lib_path) -> Union{Nothing,Dict{String,String}}

Run the Slicer over every Tier-1 candidate function (non-varargs, not
excluded, `is_c_lto_safe`), apply the hazard/size policy, and pre-flight the
surviving slices' declarations against the real `.so`. Returns `mangled => IR`
for every accepted slice, or `nothing` when the promoted module is missing
(promotion off / fallback build) or the Slicer fails on it as a whole — Tier 1
then disables loudly for this wrap.

A function whose slicing threw (`Slicer.errored`) is demoted like a refused
one, counted as `errored`, and listed in a warning: the wrap stays correct, but
each one is a Slicer bug.

Nothing is written here. Acceptance only makes a function *eligible*; whether a
call site actually materialises is decided later by `lto_shape_ok` and by the
signature dedup, so `_tier1_emit_slices!` writes the files once the final
wrapper text is known.

Hazard policy: `:varargs_callee` (calling printf via declare is fine) and
`:noinline` (correct, just not spliced) are allowed; `:setjmp_family` is gated
unless `[wrap.tier1] allow_setjmp = true`, which Windows ignores
(`_tier1_allowed_hazards`); everything else (`:weak`, `:inline_asm`,
`:module_asm`) demotes to Tier 3.
"""
function _tier1_slice_prepass(config::RepliBuildConfig, functions, dwarf_structs,
                              lib_path::String)
    build_dir = get_build_path(config)
    abi_ll = joinpath(build_dir, "$(config.project.name)_abi.ll")
    if !isfile(abi_ll)
        @warn "Tier 1 enabled but promoted module not found ($abi_ll) — " *
              "promotion is off or this is a fallback/ingest build. Tier 1 " *
              "disabled for this wrap; all functions dispatch via ccall."
        return nothing
    end

    tier1 = config.wrap.tier1
    candidates = String[]
    for func in functions
        get(func, "is_vararg", false) && continue
        mangled = String(get(func, "mangled", get(func, "name", "")))
        isempty(mangled) && continue
        (mangled in tier1.exclude || String(get(func, "name", "")) in tier1.exclude) && continue
        _is_blocking(mangled) && continue          # `[wrap] blocking`: a `ccall` the collector can run during
        is_c_lto_safe(func, dwarf_structs) || continue
        push!(candidates, mangled)
    end

    slices_dir = joinpath(get_output_path(config), "slices")
    # A policy change must not leave stale slices behind
    isdir(slices_dir) && rm(slices_dir, recursive=true, force=true)
    mkpath(slices_dir)
    isempty(candidates) && return Dict{String,String}()

    results = try
        Slicer.slice_library(abi_ll; targets=unique(candidates),
                             cache_dir=get_cache_path(config))
    catch e
        e isa InterruptException && rethrow()
        # A throw on one target comes back as its errored refusal, so what
        # reaches here failed for the module as a whole (reading or parsing it,
        # stripping debug info, the llvm.* sweep). No slice from it can be
        # trusted: the same answer as a missing promoted module.
        @warn "Tier 1: the Slicer failed on the promoted module ($abi_ll) " *
              "before slicing any function. Tier 1 disabled for this wrap; all " *
              "functions dispatch via ccall. A damaged module needs a rebuild; " *
              "anything else is a Slicer bug." exception=(e, catch_backtrace())
        return nothing
    end

    allowed_hazards = _tier1_allowed_hazards(tier1.allow_setjmp)
    max_bytes = tier1.max_slice_kb * 1024

    # A slice that is too large with the bodies of the functions it calls is
    # taken without them, as every slice was before the Slicer took them in:
    # the bodies are for what Julia's compiler can see, never worth the slice.
    fat = sort!([name for (name, r) in results
                 if Slicer.sliced(r) && r.n_embedded_fns > 0 && length(r.ir) > max_bytes])
    if !isempty(fat)
        lean = try
            Slicer.slice_library(abi_ll; targets=fat, embed_callees=false)
        catch e
            e isa InterruptException && rethrow()
            nothing
        end
        lean === nothing || merge!(results, lean)
    end

    accepted = Set{String}()
    errored_names = String[]
    n_refused = 0; n_hazard = 0; n_oversize = 0
    for (name, r) in results
        if Slicer.errored(r)
            push!(errored_names, name)
        elseif !Slicer.sliced(r)
            n_refused += 1
        elseif !all(h -> h in allowed_hazards, r.hazards)
            n_hazard += 1
        elseif length(r.ir) > max_bytes
            n_oversize += 1
        else
            push!(accepted, name)
        end
    end

    if !isempty(errored_names)
        detail = join(("$fn → $(results[fn].refusal)" for fn in sort!(errored_names)),
                      "\n    ")
        @warn """
        Tier 1: $(length(errored_names)) function(s) demoted to ccall because the Slicer
        threw while slicing them. Each emits the ccall it would with Tier 1 off, so
        this wrap is correct, but every throw here is a Slicer bug: report it with
        the lines below. Errors are not cached, so the next wrap slices these again.
            $detail
        """
    end

    # Symbol pre-flight runs BEFORE anything is handed to the emission loop —
    # a demoted function must not leave a slice for a call site to pick up.
    n_unresolved = length(_tier1_preflight!(accepted, results, lib_path))

    n_errored = length(errored_names)
    demoted = n_refused + n_errored + n_hazard + n_oversize + n_unresolved
    println("  tier1: $(length(accepted)) slices accepted" *
            (demoted == 0 ? "" :
             " ($n_refused refused, $n_errored errored, $n_hazard hazard-gated, " *
             "$n_oversize oversize, $n_unresolved unresolved-symbol → ccall)"))
    n_with_bodies = count(name -> results[name].n_embedded_fns > 0, accepted)
    n_with_bodies == 0 ||
        println("  tier1: $n_with_bodies of them hold the bodies of library functions they call")
    return Dict{String,String}(name => results[name].ir for name in accepted)
end

"""
    _render_declares_literal(declares) -> String

Render the per-slice symbol table as a Julia `Dict` literal. Emitted rather
than loaded from a side file so a vendored wrapper carries its own contract:
one file to copy, and no way to ship the table without the kernels that read it.
"""
function _render_declares_literal(declares::Dict{String,Vector{String}})::String
    isempty(declares) && return "Dict{String,Vector{String}}()"
    io = IOBuffer()
    println(io, "Dict{String,Vector{String}}(")
    for k in sort!(collect(keys(declares)))
        println(io, "        ", repr(k), " => ", repr(declares[k]), ",")
    end
    print(io, "    )")
    return String(take!(io))
end

"""
    _tier1_emit_slices!(config, func_chunks, slice_ir, const_owner) -> Vector{String}

Write exactly the slices the FINAL wrapper text reads, and return the Julia
names of the call sites that read them (the `TIER1_FUNCTIONS` surface).

The write set is derived from the post-dedup chunks rather than from the
pre-pass's accepted set, because acceptance is a strictly weaker condition than
emission and nothing else reconciles the two: the pre-pass gates on
`is_c_lto_safe`, while a call site additionally needs `lto_shape_ok` (no
Cstring/struct crossing) and must survive `_dedup_method_chunks`. Writing on
acceptance left slices on disk that no call site could reach — 19 of them in
the Hub lua wrapper, every one a `Cstring` return — sliced, pre-flighted,
shipped inside the package, and dead.

Deriving both the files and the registry from the emitted text is what keeps
them in step: a future emission branch cannot add a `_SLICE_` const without
also getting its slice written and its name registered.

A Tier-1 chunk is recognized by its `@generated function _TIER1_*` kernel; the
write set comes from the `const _SLICE_* = joinpath(...)` path constants the
kernel reads (the `read` itself now lives inside the kernel's generator, so
the const line — not a `read(` line — is the scan anchor).
"""
function _tier1_emit_slices!(config::RepliBuildConfig, func_chunks::Vector{String},
                             slice_ir::Dict{String,String},
                             const_owner::Dict{String,String})
    slices_dir = joinpath(get_output_path(config), "slices")
    mkpath(slices_dir)
    emitted = String[]
    written = Set{String}()
    declares = Dict{String,Vector{String}}()
    for chunk in func_chunks
        occursin("@generated function _TIER1_", chunk) || continue

        for m in eachmatch(r"^const (_SLICE_\w+) = joinpath\(@__DIR__, \"slices\", \"([^\"]+)\.ll\"\)"m, chunk)
            const_name, path_stem = m.captures
            mangled = get(const_owner, const_name, nothing)
            mangled === nothing &&
                error("Tier 1: emitted constant $const_name has no owning symbol — " *
                      "every slice const must come from _slice_const_name!")
            stem = Slicer.slice_file_stem(mangled)
            stem == path_stem ||
                error("Tier 1: emitted constant $const_name points at " *
                      "'$path_stem.ll' but is owned by '$mangled' — the const " *
                      "and its path have drifted apart")
            haskey(slice_ir, mangled) ||
                error("Tier 1: emitted constant $const_name reads a slice for " *
                      "'$mangled', which the pre-pass never accepted")
            mangled in written && continue
            write(joinpath(slices_dir, stem * ".ll"), slice_ir[mangled])
            push!(written, mangled)
            # Recorded off the IR being written, so the runtime check and the
            # file it guards cannot disagree (see _slice_declared_symbols).
            declares[mangled] = _slice_declared_symbols(slice_ir[mangled])
        end

        fm = match(r"^function ([A-Za-z_][A-Za-z0-9_!]*)\("m, chunk)
        fm === nothing || push!(emitted, fm.captures[1])
    end
    isempty(written) ||
        println("  tier1: $(length(written)) slices emitted " *
                "($(length(unique(emitted))) functions)")
    return emitted, declares
end


"""
    _tier1_registry_chunk(emitted, declares) -> String

The Tier-1 surface a wrapper needs to run sliced `llvmcall` call sites:
`TIER1_FUNCTIONS`, `TIER1_DECLARES`, and the runtime `_slice_symbols_resolve`
pre-flight.

**Returns `""` when `emitted` is empty — that is the gate.** Before it, a
wrapper generated with `[wrap.tier1] enable = false` still carried the entire
registry: an empty `TIER1_FUNCTIONS`, an empty `TIER1_DECLARES`, a
`_slice_symbols_resolve` nothing could call, and fourteen lines of comment
explaining a mechanism the file did not use. Roughly fifty lines of llvmcall
machinery in a wrapper containing no llvmcall.

Keyed on what was actually EMITTED, not on the config flag, which is the same
discipline as `_tier1_emit_slices!`: acceptance is strictly weaker than
emission (a slice can be accepted and still have no call site that reads it),
so a config-keyed gate could emit a registry for zero kernels. If nothing was
emitted there is nothing to register, whatever the toml says.
"""
function _tier1_registry_chunk(emitted::Vector{String},
                               declares::Dict{String,Vector{String}})::String
    isempty(emitted) && return ""
    return """
    # ── Tier 1: sliced llvmcall ───────────────────────────────────────────────
    # Each function named below carries a `_SLICE_*` path const and a
    # `@generated` kernel that picks ccall vs llvmcall ONCE, at generation time.
    # llvmcall is opportunistic — a passenger tier, never the driver — so both
    # doubts resolve to the ccall body, which is why the kernels below look
    # like they distrust their own slice:
    #   * output mode (`jl_generating_output`) — a sliced llvmcall inside a
    #     precompile worker deadlocks the JIT engine lock whenever a `declare`
    #     binds a dlopened library's symbol, so precompilation takes ccall and
    #     the first runtime call regenerates to the slice;
    #   * missing slice file — a wrapper vendored or relocated without its
    #     `slices/` directory stays a working ccall wrapper rather than failing
    #     at load or call time;
    #   * another libLLVM major — see TIER1_LIBLLVM_MAJOR below;
    #   * unresolvable declare — see _slice_symbols_resolve below.
    # Empty set ⇒ every function dispatches through ccall/thunk.
    const TIER1_FUNCTIONS = Set{String}($(repr(sort(unique(emitted)))))

    # Symbols each slice binds by `declare`, recorded off the shipped .ll files.
    const TIER1_DECLARES = $(_render_declares_literal(declares))

    # The libLLVM major that printed the slices. A slice is IR text for that
    # LLVM, and newer IR does not parse in an older one (`icmp samesign` is
    # LLVM 20, Julia 1.12 is LLVM 18), so under any other major every kernel
    # keeps its ccall body. Rebuild under the running Julia to get them back.
    const TIER1_LIBLLVM_MAJOR = $(Base.libllvm_version.major)

    \"\"\"
    Whether every symbol a slice declares can be resolved in this process.

    The wrap-time pre-flight already checked this against the library it was
    generated from — but a wrapper is portable source, and the library beside it
    at RUNTIME may not be that library. A JLL or distro build has none of the
    `__rb_*` names RepliBuild's own build exports (promoted statics, and the
    aliases a slice binds this library's own API by, so that a same-named
    export of a library loaded earlier cannot answer instead), and an unresolved
    slice declare does not raise: ORC prints `Symbols not found` and then blocks
    FOREVER on the first call. So the check is repeated here, against the
    library actually loaded, before any slice is trusted. A miss silently uses
    the ccall body, which is always correct.
    \"\"\"
    function _slice_symbols_resolve(syms)
        # Against the library this wrapper actually loaded, not the whole
        # process. POSIX RTLD_DEFAULT is not a thing on Windows — looking up
        # the `dlsym` symbol itself raised rather than answering, on every
        # Tier-1 call. Libdl.dlsym on LIB_HANDLE is GetProcAddress on PE and
        # the library-scoped lookup on ELF, matching the wrap-time pre-flight.
        h = LIB_HANDLE[]
        h == C_NULL && return false
        for s in syms
            Libdl.dlsym(h, s; throw_error = false) === nothing && return false
        end
        return true
    end

    """
end
