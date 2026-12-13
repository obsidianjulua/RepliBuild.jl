# Compiler/Tier1IR.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# What the link does for Tier 1 alone: IR sanitized for `Base.llvmcall`,
# bitcode assembly, static promotion and the exported `__rb_` aliases.

"""
    _ir_type_end(s, i) -> Union{Int,Nothing}

The byte index just past the LLVM type that starts at `s[i]`: the first space,
tab or comma at bracket depth 0, counting `[ ] { } < > ( )` and skipping quoted
names (`%"class.std::pair<int, int>"`). A type spells its elements with spaces
(`[5 x { i32, [4 x i8], ptr, ptr }]`, `[2 x [3 x i32]]`), so no token or
fixed list of shapes delimits it. `ptr addrspace(N)` is one type. `nothing`
when the brackets do not balance before the line ends.
"""
function _ir_type_end(s::AbstractString, i::Int)
    cu = codeunits(s)
    n = length(cu)
    depth = 0
    j = i
    while j <= n
        c = cu[j]
        if c == UInt8('"')
            q = findnext(==(UInt8('"')), cu, j + 1)
            q === nothing && return nothing
            j = q + 1
            continue
        elseif c in (UInt8('['), UInt8('{'), UInt8('<'), UInt8('('))
            depth += 1
        elseif c in (UInt8(']'), UInt8('}'), UInt8('>'), UInt8(')'))
            depth -= 1
            depth < 0 && return nothing
        elseif depth == 0 && c in (UInt8(' '), UInt8('\t'), UInt8(','))
            break
        end
        j += 1
    end
    depth == 0 || return nothing
    j > i || return nothing
    as = match(r"^\s+addrspace\(\d+\)", SubString(s, j))
    as === nothing || (j += ncodeunits(as.match))
    return j
end

const _IR_GLOBAL_HEAD = r"^(@[\w][\w.]*\s*=\s*)(.*?)(?<![@%.$])\b(global|constant)\b\s+"

"""
    _externalize_global_definition(line) -> String

`@g = <linkage…> global|constant <type> <initializer>…` becomes
`@g = external global|constant <type>`, so a module loaded beside its `.so`
declares the global instead of defining it twice. A line with nothing after
the type is a declaration already and passes through, and so does a hidden,
protected, internal or private definition: the `.so` exports no symbol for it.
A definition whose type cannot be delimited is kept, with a warning naming the
global, never rewritten into a truncated declaration (wasm3's
`@preopen = external global [5`, which no LLVM parses).
"""
function _externalize_global_definition(line::AbstractString)
    gm = match(_IR_GLOBAL_HEAD, line)
    gm === nothing && return line
    occursin(r"\b(?:private|internal|hidden|protected)\b", gm[2]) && return line
    start = gm.offset + ncodeunits(gm.match)
    stop = _ir_type_end(line, start)
    if stop === nothing
        name = strip(rstrip(strip(gm[1]), '='))
        @warn "IR sanitizer: cannot delimit the type of global $name; keeping its definition" maxlog = 20
        return line
    end
    # A definition carries an initializer after the type.
    occursin(r"^\s+\S", SubString(line, stop)) || return line
    type_str = SubString(line, start, prevind(line, stop))
    # What a declaration must keep to name the same object: thread-local
    # storage and the address space. Linkage, visibility, dllexport and
    # unnamed_addr belong to the definition.
    kept = String[]
    tl = match(r"\bthread_local(?:\(\w+\))?", gm[2])
    tl === nothing || push!(kept, tl.match)
    as = match(r"\baddrspace\(\d+\)", gm[2])
    as === nothing || push!(kept, as.match)
    quals = isempty(kept) ? "" : join(kept, " ") * " "
    return "$(gm[1])external $(quals)$(gm[3]) $(type_str)"
end

"""
    sanitize_ir_for_julia(ir_text::String) -> String

Sanitize LLVM IR text for compatibility with Julia's internal LLVM (18).
Strips LLVM 19–22 attributes/instructions, debug metadata, and converts varargs
function bodies to extern declarations (va_start/va_end can't be JIT-compiled).
Uses `inlinehint` (not `alwaysinline`) to avoid recursive inliner explosion on
large modules.

Coverage by LLVM version:
  19: GEP nuw, #dbg_* records, inrange(), captures(), dead_on_unwind,
      initializes(), allocptr, icmp samesign, range(), trunc nuw/nsw,
      zext/uitofp nneg
  20: GEP nusw, or disjoint, fptrunc/fpext fast-math flags, ptrtoaddr→ptrtoint
  21: (covered by 19 patterns — captures/dead_on_unwind/allocptr landed here)
  22: ptrtoaddr instruction

This is the single source of truth for IR compatibility — used by both the C source
LTO pipeline and the MLIR AOT thunks pipeline.
"""
function sanitize_ir_for_julia(ir_text::String)::String
    # ── Phase 1: Multiline patterns (require full-string context) ──────────
    # Rewrite attribute blocks: keep only inlinehint + target-cpu/features
    ir_text = replace(ir_text,
        r"^(attributes\s+#\d+\s*=\s*\{)[^}]*(\})"m => function(m)
            cpu_m  = match(r"\"target-cpu\"=\"([^\"]+)\"", m)
            feat_m = match(r"\"target-features\"=\"([^\"]+)\"", m)
            extras = String[]
            cpu_m  !== nothing && push!(extras, "\"target-cpu\"=\"$(cpu_m[1])\"")
            feat_m !== nothing && push!(extras, "\"target-features\"=\"$(feat_m[1])\"")
            inner = isempty(extras) ? "inlinehint" : "inlinehint " * join(extras, " ")
            hdr_end = findfirst('{', m)
            "$(m[1:hdr_end]) $inner }"
        end)
    # Remove varargs function bodies — va_start/va_end intrinsics can't be JIT-resolved.
    # Two strategies depending on linkage:
    #  * Default-visibility symbols → convert to extern declarations; calls route
    #    through the shared library at runtime.
    #  * Hidden/protected (e.g. Lua's LUAI_FUNC = visibility("internal")) → cannot
    #    become declarations because the .so doesn't export them. Replace the body
    #    with `unreachable` so the symbol remains defined for internal references
    #    but the va_start/va_end calls are gone. The wrapper only calls exported
    #    APIs, so these internal helpers are never actually invoked from Julia.
    ir_text = replace(ir_text,
        r"^(define\s[^\n]*\.\.\.[^\n]*\{)\n(.*?)\n(\})"ms => function(m)
            sig_match = match(r"define\s+(.*?)\s+(@\w+)\s*\(([^)]*)\)", m)
            if sig_match !== nothing
                if occursin(r"\b(?:hidden|protected)\b", sig_match[1])
                    return "$(m[1:findfirst('{', m)])\nentry:\n  unreachable\n}"
                end
                linkage = replace(sig_match[1], r"\b(internal|private)\s*" => "")
                "declare $(linkage) $(sig_match[2])($(sig_match[3]))"
            else
                m
            end
        end)

    # ── Phase 1.5: lifetime intrinsic arity upgrade ───────────────────────
    # System llvm-link (LLVM 22) drops the size argument from
    # `llvm.lifetime.start/end` intrinsics during the link step, producing the
    # 1-arg form that LLVM 22+ uses. Julia 1.12 ships LLVM 18, whose verifier
    # rejects the 1-arg form (it expects `i64 immarg, ptr nocapture`). Restore
    # the 2-arg form using `i64 -1` as the size — LLVM 18's documented sentinel
    # for "unknown/whole-allocation" lifetime markers.
    ir_text = replace(ir_text,
        r"(call\s+void\s+@llvm\.lifetime\.(?:start|end)\.p0\()(ptr\b)" =>
        s"\1i64 -1, \2")
    ir_text = replace(ir_text,
        r"(declare\s+void\s+@llvm\.lifetime\.(?:start|end)\.p0\()(ptr\s+(?:captures\(none\)|nocapture)?)" =>
        s"\1i64 immarg, ptr nocapture")

    # ── Phase 2: Single-pass line processing ───────────────────────────────
    # All per-line transformations and filtering in one streaming pass.
    # Avoids ~15 full-string allocations and 2 split/join cycles from the
    # original implementation. Per-line replace() on SubString only allocates
    # when a pattern actually matches, so most lines pass through cheaply.
    io = IOBuffer(sizehint=sizeof(ir_text))
    first_line = true
    for line in eachsplit(ir_text, '\n')
        # ── Skip lines ──
        # Debug metadata entries (numbered and named)
        if occursin(r"^![0-9]+\s*=\s*(distinct\s+)?!", line)
            continue
        end
        if occursin(r"^![a-zA-Z].*=\s*!\{", line)
            continue
        end
        # #dbg_* record lines (LLVM 19+ debug records)
        if occursin(r"^\s*#dbg_[a-z]+\(", line)
            continue
        end
        # noalias scope intrinsics — reference metadata we've already skipped
        if occursin(r"^\s*(tail\s+)?call void @llvm\.experimental\.noalias\.scope\.decl\(", line)
            continue
        end
        # @llvm.dbg.{declare,value,label} calls — reference numbered metadata
        # nodes we drop above; without the skip, llvm-as fails with
        # "use of undefined metadata !N". Their declarations elsewhere are
        # harmless (unused). Match both `call void @llvm.dbg.X(...)` and the
        # tail-call form.
        if occursin(r"^\s*(tail\s+)?call void @llvm\.dbg\.(?:declare|value|label|addr|assign)\(", line)
            continue
        end
        # va_start/va_end intrinsic declarations are kept: hidden vararg function
        # bodies survive the Phase-1 strip and need these intrinsics for codegen.

        # ── Per-line replacements ──
        # Every keyword strip below is anchored with `(?<![@%.$])` as well as
        # `\b`: `\b` holds between `@` and a letter, so a C function named
        # `range` or `captures` lost its name at every call (`call i32 @`).
        line = replace(line, r"(?<![@%.$])\bnoinline\b" => "")
        line = replace(line, r"(?<![@%.$])\boptnone\b" => "")
        # LLVM 19–22 instruction-level compatibility
        # GEP flags: nuw (19), nusw (20) — strip any combination
        line = replace(line, r"\bgetelementptr inbounds( nuw| nusw)+" => "getelementptr inbounds")
        line = replace(line, r"\bgetelementptr( nuw| nusw)+\b" => "getelementptr")
        line = replace(line, r"(?<![@%.$])\binrange\([^)]*\)\s*" => "")
        line = replace(line, r"(?<![@%.$])\bcaptures\([^)]*\)\s*" => "")
        line = replace(line, r"(?<![@%.$])\bdead_on_unwind\b\s*" => "")
        line = replace(line, r"(?<![@%.$])\binitializes\((?:\([^)]*\),?\s*)+\)\s*" => "")
        line = replace(line, r"(?<![@%.$])\ballocptr\b\s*" => "")
        line = replace(line, r"\bicmp samesign\b" => "icmp")
        line = replace(line, r"(?<![@%.$])\brange\([^)]*\)\s*" => "")
        line = replace(line, r"\btrunc (nuw |nsw )+" => "trunc ")
        line = replace(line, r"\b(uitofp|zext) nneg " => s"\1 ")
        # LLVM 20: disjoint flag on or instruction
        line = replace(line, r"\bor disjoint\b" => "or")
        # LLVM 20: fast-math flags on fptrunc/fpext (pre-18 only supported these on fadd/fmul etc.)
        line = replace(line, r"\bfptrunc\s+(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)\s+)+" => "fptrunc ")
        line = replace(line, r"\bfpext\s+(?:(?:fast|nnan|ninf|nsz|arcp|contract|afn|reassoc)\s+)+" => "fpext ")
        # LLVM 22: ptrtoaddr (ptrtoint without provenance capture) — downgrade to ptrtoint
        line = replace(line, r"(?<![@%.$])\bptrtoaddr\b" => "ptrtoint")
        # Strip metadata references (!dbg, !tbaa, !llvm.loop, etc.)
        line = replace(line, r",?\s*![a-zA-Z_.]+\s+![0-9]+" => "")

        # ── Global variable externalization ──
        # Convert externally-visible global definitions to external declarations.
        # Prevents "Duplicate definition" JIT errors when .so is also loaded via dlopen.
        # EXCEPTION: hidden/protected visibility symbols are not exported by the .so
        # (e.g. Lua's LUAI_DDEC marks tables like luaP_opmodes as visibility("internal")),
        # so externalizing them would create unresolvable JIT references. Keep the
        # definition local to the bitcode — there's no .so symbol to clash with.
        line = _externalize_global_definition(line)

        # ── Write line ──
        if !first_line
            write(io, '\n')
        end
        first_line = false
        write(io, line)
    end

    return String(take!(io))
end

"""
Assemble LLVM IR text (.ll) to bitcode (.bc).
Uses Julia's own libLLVM via the C API (LLVMParseIRInContext + LLVMWriteBitcodeToFile)
to guarantee bitcode version compatibility with Base.llvmcall.
Falls back to Clang_unified_jll, then system llvm-as.
"""
function assemble_bitcode(ll_path::String, bc_path::String)
    # Primary: use Julia's own libLLVM directly — guaranteed version match
    if _assemble_bitcode_libllvm(ll_path, bc_path)
        return
    end

    # Fallback 1: Clang_unified_jll
    try
        Clang_mod = Base.require(Base.PkgId(Base.UUID("40e3b903-d033-50b4-a0cc-940c62c95e31"), "Clang"))
        if isdefined(Clang_mod, :Clang_unified_jll)
            clang_cmd = Clang_mod.Clang_unified_jll.clang()
            cmd = `$(clang_cmd) -Wno-override-module -O0 -x ir -emit-llvm -c $ll_path -o $bc_path`
            run(cmd)
            if isfile(bc_path)
                return
            end
        end
    catch e
        # Silently fallback
    end

    # Fallback 2: system llvm-as
    (bc_out, bc_exit) = BuildBridge.execute("llvm-as", [ll_path, "-o", bc_path])
    if bc_exit != 0
        @warn "Failed to assemble bitcode for LTO: $bc_out"
    end
end

# libLLVM path and handle cached at module level
const _LIBLLVM_PATH = Ref{String}("")
const _LIBLLVM_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)

function _get_libllvm_path()
    if isempty(_LIBLLVM_PATH[])
        for lib in Libdl.dllist()
            if occursin("libLLVM", lib)
                _LIBLLVM_PATH[] = lib
                break
            end
        end
    end
    return _LIBLLVM_PATH[]
end

"""Return a cached dlopen handle for Julia's libLLVM. Opened once, never closed (process-lifetime)."""
function _get_libllvm_handle()
    if _LIBLLVM_HANDLE[] == C_NULL
        path = _get_libllvm_path()
        isempty(path) && return C_NULL
        _LIBLLVM_HANDLE[] = Libdl.dlopen(path)
    end
    return _LIBLLVM_HANDLE[]
end

"""
Parse LLVM IR text and write bitcode using Julia's own libLLVM C API.
Returns true on success, false on failure.
"""
function _assemble_bitcode_libllvm(ll_path::String, bc_path::String)::Bool
    h = _get_libllvm_handle()
    h == C_NULL && return false

    ir_text = read(ll_path, String)
    ctx = C_NULL
    mod_ptr = Ref{Ptr{Cvoid}}(C_NULL)
    msg_ptr = Ref{Ptr{UInt8}}(C_NULL)

    # GC.@preserve ir_text: LLVMCreateMemoryBufferWithMemoryRange borrows ir_text's
    # memory (RequiresNullTerminator=0, no copy). The buffer is consumed by
    # LLVMParseIRInContext, but the parser reads from ir_text's backing array
    # during parsing. Without @preserve, GC could collect ir_text mid-parse.
    GC.@preserve ir_text try
        ctx = ccall(Libdl.dlsym(h, :LLVMContextCreate), Ptr{Cvoid}, ())
        ctx == C_NULL && return false

        buf = ccall(Libdl.dlsym(h, :LLVMCreateMemoryBufferWithMemoryRange),
            Ptr{Cvoid},
            (Ptr{UInt8}, Csize_t, Cstring, Cint),
            ir_text, sizeof(ir_text), "lto_ir", 0)
        buf == C_NULL && return false

        # LLVMParseIRInContext takes ownership of buf — do not dispose it
        status = ccall(Libdl.dlsym(h, :LLVMParseIRInContext),
            Cint,
            (Ptr{Cvoid}, Ptr{Cvoid}, Ref{Ptr{Cvoid}}, Ref{Ptr{UInt8}}),
            ctx, buf, mod_ptr, msg_ptr)

        if status != 0
            if msg_ptr[] != C_NULL
                errmsg = unsafe_string(msg_ptr[])
                ccall(Libdl.dlsym(h, :LLVMDisposeMessage), Cvoid, (Ptr{UInt8},), msg_ptr[])
                @warn "libLLVM IR parse failed: $(first(errmsg, 200))"
            end
            return false
        end

        rc = ccall(Libdl.dlsym(h, :LLVMWriteBitcodeToFile),
            Cint,
            (Ptr{Cvoid}, Cstring),
            mod_ptr[], bc_path)

        if rc != 0
            @warn "libLLVM failed to write bitcode to $bc_path"
            return false
        end

        return isfile(bc_path)
    catch e
        @debug "libLLVM assemble_bitcode failed" exception=(e, catch_backtrace())
        return false
    finally
        if mod_ptr[] != C_NULL
            ccall(Libdl.dlsym(h, :LLVMDisposeModule), Cvoid, (Ptr{Cvoid},), mod_ptr[])
        end
        if ctx != C_NULL
            ccall(Libdl.dlsym(h, :LLVMContextDispose), Cvoid, (Ptr{Cvoid},), ctx)
        end
    end
end

"""
    _promote_statics_libllvm(in_ll, out_ll, lib_token; aliases=nothing) -> Union{Nothing,Dict{String,String}}

Static-promotion pass for the llvmcall slicing contract: rename every
**function or mutable global** that is not already exportable from the `.so`'s
dynamic symbol table — internal/private linkage, OR external linkage with
hidden/protected visibility (e.g. Lua's `LUAI_FUNC` functions like `luaF_close`) —
to an exported `__rb_<lib_token>_<name>` symbol (external linkage, default
visibility). The `.so` built from the promoted module then carries exactly one
copy of every mutable datum and every non-exported function body, which
per-function bitcode slices bind to by `declare` — instead of embedding duplicate
definitions (the cJSON `static global_error` divergence class) or leaving a slice
`declare` unresolvable (the hidden-visibility JIT-deadlock class).

Internal **constant** globals (string literals, lookup tables) are deliberately
left internal: slices may embed constants safely, and promoting them would
bloat the dynamic symbol table for nothing. Constants that are external-but-
hidden are promoted anyway — the Slicer binds those by `declare`, not by
embedding, so they have to be dlsym-able.

With `aliases` a `Dict`, the pass also gives every symbol the module defines
AND exports — external linkage, default visibility: the public API — a second
exported name, the LLVM alias `__rb_<lib_token>_<name>`, and records
`public name => alias name` in it (`_alias_exports!`). A slice that calls another
public function of its own library declares that function, and ORC resolves a
`declare` process-wide, so declaring the public name binds whichever library
defined it first: Julia loads its own `libz.so.1` at startup, and the Hub's zlib
ran `gzclose` as a slice whose `gzclose_w` was Julia's. The alias is a name no
other library carries, so the Slicer declares it instead
(`Slicer._claim_rb_aliases!`). `link_optimize_ir` asks for the aliases only when
`[wrap.tier1] enable` is set: nothing else binds by `declare`, and a tier1-off
build keeps its dynamic symbol table, and so its `LIBRARY_SHA`, as before.

Runs post-optimization so internal linkage still fed IPO, on the exact module
that becomes both the `.so` and the slice source — one truth, bit-identical
code on both sides. Returns the old→new name map (possibly empty), or
`nothing` on failure so the caller can hard-error (in-process doctrine).
"""
function _promote_statics_libllvm(in_ll::String, out_ll::String, lib_token::String;
                                  aliases::Union{Nothing,Dict{String,String}} = nothing)
    local_linkages = (LLVM.API.LLVMInternalLinkage, LLVM.API.LLVMPrivateLinkage)
    hidden_viz     = (LLVM.API.LLVMHiddenVisibility, LLVM.API.LLVMProtectedVisibility)
    # A symbol is dlsym-bindable from a slice only if it reaches the .so's dynamic
    # symbol table: external linkage AND default visibility. So anything a slice may
    # `declare` that is NOT already exportable must be promoted:
    #   * internal/private linkage — static fns, file-local mutable state; OR
    #   * external linkage but hidden/protected visibility — e.g. Lua's LUAI_FUNC
    #     functions (luaF_close &c.), which the optimizer leaves as `define hidden`.
    # That second class is why gating de-hiding on `enable_lto` was wrong: the slicing
    # path runs with enable_lto=false, so those symbols stayed out of the dynsym and a
    # Tier-1 `llvmcall` referencing one deadlocked the JIT (`Symbols not found`).
    # Renaming (not just de-hiding in place) also keeps these internals OUT of the wrap
    # surface: DWARF still names the original, so the `__rb_*` symbol has no DWARF match
    # and `extract_symbols_from_binary` filters it.
    needs_promotion(gv) = LLVM.linkage(gv) in local_linkages || LLVM.visibility(gv) in hidden_viz
    try
        promoted = Dict{String,String}()
        LLVM.Context() do _
            mod = parse(LLVM.Module, read(in_ll, String))

            promote!(gv, old_name) = begin
                LLVM.linkage!(gv, LLVM.API.LLVMExternalLinkage)
                LLVM.visibility!(gv, LLVM.API.LLVMDefaultVisibility)  # into the .so's dynsym
                LLVM.name!(gv, "__rb_$(lib_token)_$(old_name)")
                # Read back: LLVM uniquifies on collision, the map must hold truth.
                promoted[old_name] = LLVM.name(gv)
            end

            for f in LLVM.functions(mod)
                LLVM.isdeclaration(f) && continue        # only definitions (never `declare` externs)
                needs_promotion(f) || continue
                old = LLVM.name(f)
                (isempty(old) || startswith(old, "llvm.") || startswith(old, "__rb_")) && continue
                promote!(f, old)
            end
            for gv in LLVM.globals(mod)
                LLVM.isdeclaration(gv) && continue       # only defined globals
                needs_promotion(gv) || continue
                # INTERNAL constants stay internal: no symbol exists, so the Slicer
                # embeds them, and read-only data has no divergence class. A constant
                # that is external-but-HIDDEN is the opposite case — the Slicer's
                # boundary policy reads "not local linkage" as "a symbol exists" and
                # binds it by `declare`, but hidden keeps it out of the dynsym. Lua's
                # LUAI_DDEF tables (`luaT_typenames_`) are exactly this, and left
                # unpromoted they cost lua_typename/luaL_checktype/luaL_tolstring/
                # luaL_typeerror their Tier-1 slices.
                #
                # `LLVMIsGlobalConstant`, not `LLVM.isconstant`: on LLVM.jl 10 that
                # asks whether a value is an LLVM Constant, which every global is,
                # so no internal mutable static would be promoted.
                (LLVM.API.LLVMIsGlobalConstant(gv) != 0 &&
                 LLVM.linkage(gv) in local_linkages) && continue
                old = LLVM.name(gv)
                (isempty(old) || startswith(old, "llvm.") || startswith(old, "__rb_")) && continue
                promote!(gv, old)
            end

            # After the renames, so a promoted `__rb_*` definition is never
            # aliased a second time and the alias set is exactly the public API.
            aliases === nothing || _alias_exports!(mod, lib_token, aliases)

            open(out_ll, "w") do io
                print(io, string(mod))
            end
        end
        return isfile(out_ll) ? promoted : nothing
    catch e
        @debug "LLVM.jl in-process static promotion failed" exception=(e, catch_backtrace())
        return nothing
    end
end

"""
    _alias_exports!(mod, lib_token, aliases)

Give every exported definition of `mod` — a function or global with external
linkage and default visibility, which is what reaches the dynamic symbol table
under its own name — the exported LLVM alias `__rb_<lib_token>_<name>`, and
record `name => alias name` in `aliases`. The alias is the same address under a
name only this library carries, so a slice can bind the library's own symbol
without sharing a namespace with every other library the process loaded first
(`Slicer._claim_rb_aliases!` turns the slice's `declare @name` into
`declare @__rb_<lib>_name`).

Skipped, and therefore declared by their public name as before: declarations
(the library does not define them, so there is nothing of its own to bind),
weak and `available_externally` definitions (a slice reaching a weak symbol
carries the `:weak` hazard and is demoted), `llvm.*` intrinsics, symbols already
promoted to `__rb_*`, and thread-local globals, which the C API cannot declare an
alias for. The Slicer then keeps a declaration's name, demotes a weak symbol
through its hazard, and refuses a thread-local global. A `dllexport`
definition gets a `dllexport` alias, so on PE the alias reaches the export
directory whenever its aliasee does; on ELF the storage class is a no-op.

The alias name is read back after creation: LLVM uniquifies on collision, and
the map must hold what the module actually says.
"""
function _alias_exports!(mod, lib_token::String, aliases::Dict{String,String})
    for gv in Iterators.flatten((LLVM.functions(mod), LLVM.globals(mod)))
        LLVM.isdeclaration(gv) && continue
        LLVM.linkage(gv) == LLVM.API.LLVMExternalLinkage || continue
        LLVM.visibility(gv) == LLVM.API.LLVMDefaultVisibility || continue
        name = LLVM.name(gv)
        (isempty(name) || startswith(name, "llvm.") || startswith(name, "__rb_")) && continue
        gv isa LLVM.GlobalVariable && LLVM.API.LLVMIsThreadLocal(gv) != 0 && continue
        addrspace = LLVM.API.LLVMGetPointerAddressSpace(LLVM.API.LLVMTypeOf(gv))
        alias = LLVM.API.LLVMAddAlias2(mod, LLVM.API.LLVMGlobalGetValueType(gv), addrspace,
                                       gv, "__rb_$(lib_token)_$(name)")
        LLVM.API.LLVMSetLinkage(alias, LLVM.API.LLVMExternalLinkage)
        LLVM.API.LLVMSetVisibility(alias, LLVM.API.LLVMDefaultVisibility)
        LLVM.API.LLVMSetDLLStorageClass(alias, LLVM.API.LLVMGetDLLStorageClass(gv))
        aliases[name] = _llvm_value_name(alias)
    end
    return aliases
end

"The name of a raw `LLVMValueRef` (an alias has no LLVM.jl wrapper type)."
function _llvm_value_name(ref::LLVM.API.LLVMValueRef)::String
    len = Ref{Csize_t}(0)
    p = LLVM.API.LLVMGetValueName2(ref, len)
    return p == C_NULL ? "" : unsafe_string(Ptr{UInt8}(p), len[])
end
