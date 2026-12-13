# Compiler/LinkIR.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# Per-file IR -> one linked, optimized module: response files,
# `link_optimize_ir`, and the in-process link and opt on Julia's libLLVM.

# =============================================================================
# LINKING: LLVM IR → Optimized IR
# =============================================================================

# Windows' CreateProcess accepts at most 32,767 characters of command line, and a
# link names every translation unit. llamacpp with ggml-vulkan has 384, whose IR
# paths came to ~39,000 characters from the Hub's checkout depth: llvm-link never
# started, and neither did the clang fallback after it. llvm-link and clang both
# read arguments from a response file (`@file`), so past this many characters the
# inputs go to one. Windows only: Linux's ARG_MAX is about 2 MB.
const _RSP_THRESHOLD = 30_000   # of 32,767: room for the program path and quoting

# What the command line costs: each argument plus a separator, and two quotes
# around one that holds a space.
_cmdline_chars(args) = sum(a -> length(a) + 1 + (occursin(' ', a) ? 2 : 0), args; init=0)

"""
    _args_with_response_file(head, inputs, tail, rsp_path;
                             windows = Sys.iswindows(), threshold = _RSP_THRESHOLD)

`vcat(head, inputs, tail)`, or, on Windows when that would be longer than
`threshold` characters, `vcat(head, ["@rsp_path"], tail)` with `inputs` written to
`rsp_path`. Only the inputs move: callers inspect the flags (`_clang_for_c_bucket`
looks for `-S`, `-c`, `--sysroot`, `-rtlib`).

The two readers tokenize differently. llvm-link, like any LLVM tool built for
Windows, reads a response file by Windows rules, where a backslash is literal. The
clang driver reads it by GNU rules unless it is clang-cl, and there a backslash
escapes the next character, so `C:\\Users\\x.ll` reaches it as `C:Usersx.ll`. One
double-quoted, `/`-separated path per line reads the same to both. An input with a
quote or a line break cannot be written that way, and is refused.
"""
function _args_with_response_file(head::Vector{String}, inputs::Vector{String},
                                  tail::Vector{String}, rsp_path::AbstractString;
                                  windows::Bool = Sys.iswindows(),
                                  threshold::Int = _RSP_THRESHOLD)
    args = vcat(head, inputs, tail)
    (windows && _cmdline_chars(args) > threshold) || return args
    for f in inputs
        any(c -> c in ('"', '\n', '\r'), f) &&
            error("Cannot pass $(repr(f)) to the linker in a response file: " *
                  "the path contains a quote or a line break.")
    end
    mkpath(dirname(rsp_path))
    open(rsp_path, "w") do io
        for f in inputs
            print(io, '"', replace(f, '\\' => '/'), "\"\n")
        end
    end
    return vcat(head, ["@" * rsp_path], tail)
end

"""
Link multiple LLVM IR files and optimize.
Returns linked IR path (String) or original IR files (Vector{String}) on llvm-link failure.
"""
function link_optimize_ir(config::RepliBuildConfig, ir_files::Vector{String}, output_name::String)
    # Link and optimize IR

    if isempty(ir_files)
        error("No IR files to link")
    end

    # Output path
    build_dir = get_build_path(config)
    linked_ir = joinpath(build_dir, output_name * "_linked.ll")

    # In-process vs external pipeline selection.
    #
    # For C, the IR was emitted by the JLL clang, which ships pinned to the same
    # LLVM version as Julia's resident libLLVM (both 18.1.7 on Julia 1.12). That
    # invariant — JLL clang version == Base.libllvm_version — holds across Julia
    # releases because they ship together, so there is no version skew and the
    # in-process libLLVM link/opt path is safe (no silent DWARF-record dropping).
    # It is therefore the default for C. A failure in the in-process path is a
    # hard error, not a silent downgrade, so regressions surface; set
    # `[link] fallback = true` in replibuild.toml to use the external
    # llvm-link/opt pipeline instead. C++ always uses the external pipeline.
    use_inprocess = config.wrap.language == :c && !config.link.fallback

    if use_inprocess
        if !_link_ir_libllvm(ir_files, linked_ir)
            error("In-process libLLVM link failed for C source. " *
                  "Set `[link] fallback = true` in replibuild.toml to use external llvm-link.")
        end
    else
        # C fallback must not pick PATH's LLVM 22 opt against JLL clang 20 IR —
        # that parse-fails inside create_library as "unterminated attribute
        # group" on `nocreateundeforpoison`, which does not name the versions.
        if config.wrap.language == :c && LLVMEnvironment.c_toolchain_bin_dir() === nothing
            major = Base.libllvm_version.major
            error("C `[link] fallback = true` needs llvm-link/opt at Julia's " *
                  "libLLVM $major, not a different major on PATH. Default C is " *
                  "in-process (`fallback = false`). To use the hatch, set " *
                  "REPLIBUILD_LLVM_C_BIN to a matching bin.")
        end
        llvm_link_tool = LLVMEnvironment.resolve_tool("llvm-link", config.wrap.language)
        link_args = _args_with_response_file(["-S"], ir_files, ["-o", linked_ir],
                                             joinpath(build_dir, output_name * "_link.rsp"))
        (output, exitcode) = BuildBridge.execute(llvm_link_tool, link_args)
        _assert_debug_info_kept(output, "llvm-link")

        if exitcode != 0 || !isfile(linked_ir)
            # llvm-link crashed or failed (common with very large IR modules).
            # Fall back: let clang handle linking at binary creation time. A tool
            # that never started did not fail, so that warning says what stopped it.
            if exitcode == BuildBridge.SPAWN_FAILED
                @warn "llvm-link was not run, falling back to clang-based linking: $output"
            else
                @warn "llvm-link failed (exit $exitcode), falling back to clang-based linking"
            end
            return ir_files
        end
    end

    # Optimize if requested
    opt_level = config.link.optimization_level
    if opt_level != "0"

        optimized_ir = joinpath(build_dir, output_name * "_opt.ll")

        if use_inprocess
            if !_optimize_ir_libllvm(linked_ir, optimized_ir, opt_level)
                error("In-process libLLVM opt (default<O$opt_level>) failed for C source. " *
                      "Set `[link] fallback = true` in replibuild.toml to use external opt.")
            end
            linked_ir = optimized_ir
        else
            opt_args = ["-S", "-O$opt_level", linked_ir, "-o", optimized_ir]
            opt_tool = LLVMEnvironment.resolve_tool("opt", config.wrap.language)
            (output, exitcode) = BuildBridge.execute(opt_tool, opt_args)

            if exitcode != 0
                @warn "Optimization failed, using unoptimized IR"
            elseif isfile(optimized_ir)
                linked_ir = optimized_ir
            end
        end
    end

    # Static promotion (llvmcall slicing contract): rename internal statics —
    # functions + mutable globals — to exported `__rb_<lib>_*` symbols, so
    # per-function slices can `declare` and bind to the .so's single copy of
    # every mutable datum. Must run BEFORE the LTO bitcode emission below so
    # the .so and the slice source are the same promoted module. In-process C
    # only; a failure is a hard error (no silent downgrade), matching the
    # link/opt steps. Always clear a stale map first so a knob flip or a
    # fallback build can't serve a previous build's map.
    promoted_map_path = joinpath(build_dir, "promoted_symbols.json")
    aliases_map_path = joinpath(build_dir, "exported_aliases.json")
    rm(promoted_map_path, force=true)
    rm(aliases_map_path, force=true)
    if use_inprocess && config.link.promote_statics
        lib_token = replace(output_name, r"[^A-Za-z0-9]" => "_")
        abi_ir = joinpath(build_dir, output_name * "_abi.ll")
        # With Tier 1 on, every exported definition also gets its `__rb_` alias,
        # the name a slice declares it by (see `_alias_exports!`). Off, the
        # module and the library's symbol table are exactly what they were.
        aliases = config.wrap.tier1.enable ? Dict{String,String}() : nothing
        promoted = _promote_statics_libllvm(linked_ir, abi_ir, lib_token; aliases)
        if promoted === nothing
            error("In-process static promotion failed for C source. " *
                  "Set `[link] promote_statics = false` to skip promotion, or " *
                  "`[link] fallback = true` for the external pipeline.")
        end
        linked_ir = abi_ir
        open(promoted_map_path, "w") do io
            JSON.print(io, promoted, 2)
        end
        if aliases !== nothing
            open(aliases_map_path, "w") do io
                JSON.print(io, aliases, 2)
            end
        end
    end

    # If LTO is enabled, the .so must export every internal symbol the JIT-loaded
    # bitcode references. Source-level `__attribute__((visibility("hidden")))`
    # (e.g. Lua's LUAI_DDEC / LUAI_FUNC) keeps internal globals/functions out of
    # the .so's dynamic symbol table — the JIT then can't resolve them when it
    # processes external references, OR (worse) defines its own private copy
    # that diverges from the .so's view, leading to runtime segfaults.
    # Strip hidden/protected visibility from globals and functions in the linked
    # IR before producing either the .so or the LTO bitcode. Single source of
    # truth: the .so as authoritative data store; the bitcode as inlinable code.
    if config.link.enable_lto
        linked_text = read(linked_ir, String)
        # Globals: `@name = hidden ...` → `@name = ...`
        linked_text = replace(linked_text,
            r"^(@[\w][\w.]*\s*=\s*)(?:hidden|protected)\s+"m => s"\1")
        # Functions: `define hidden ...` / `declare protected ...` → strip token
        linked_text = replace(linked_text,
            r"^((?:define|declare)\s+)(?:hidden|protected)\s+"m => s"\1")
        write(linked_ir, linked_text)
    end

    # If LTO is enabled, also emit a binary bitcode file (.bc)
    # for Julia's LLVM compiler to consume via llvmcall
    if config.link.enable_lto
        output_dir = get_output_path(config)
        mkpath(output_dir)

        lto_ir_text = read(linked_ir, String)
        lto_ir_text = sanitize_ir_for_julia(lto_ir_text)

        filtered_ll_path = joinpath(output_dir, "$(output_name)_lto.ll")
        write(filtered_ll_path, lto_ir_text)

        # Now compile the filtered IR to bitcode
        bitcode_file = joinpath(output_dir, "$(output_name)_lto.bc")
        assemble_bitcode(filtered_ll_path, bitcode_file)
    end

    return linked_ir
end

"""
Link multiple `.ll` files in-process via LLVM.jl (`LLVM.link!` over Julia's
resident libLLVM) and write the merged module as text IR to `output_ll`.
Returns true on success, false on any failure (parse, link, write, exception)
so the caller can fall back to external `llvm-link`.

Each input is run through `sanitize_ir_for_julia` before parse, since system
clang may emit attributes/instructions newer than Julia's libLLVM accepts.
`LLVM.link!` consumes the source module — do not dispose it after linking.
"""
function _link_ir_libllvm(ir_files::Vector{String}, output_ll::String)::Bool
    isempty(ir_files) && return false
    try
        LLVM.Context() do _
            # Parse raw, debug-bearing IR. We deliberately do NOT call
            # sanitize_ir_for_julia here: stripping debug metadata pre-link
            # would propagate into the linked output and erase DWARF from the
            # resulting .so, breaking the wrapper generator. If libLLVM rejects
            # the IR (e.g. clang LLVM 22 features on Julia 1.12's libLLVM 18),
            # the parse throws, this function returns false, and the caller
            # falls back to external llvm-link which preserves debug info.
            dst = parse(LLVM.Module, read(first(ir_files), String))
            for path in ir_files[2:end]
                src = parse(LLVM.Module, read(path, String))
                LLVM.link!(dst, src)  # wraps LLVMLinkModules2 — src is consumed
            end
            open(output_ll, "w") do io
                print(io, string(dst))
            end
        end
        return isfile(output_ll)
    catch e
        @debug "LLVM.jl in-process link failed, falling back to external llvm-link" exception=(e, catch_backtrace())
        return false
    end
end

"""
Optimize a `.ll` file in-process via Julia's resident libLLVM, running the new
pass-manager `default<O\$opt_level>` pipeline, and write the optimized module to
`out_ll`. Returns true on success, false on any failure so the caller can decide
whether to hard-error (in-process mode) or fall back to external `opt`.

`opt_level` is the bare level token already stripped of any leading `O`
(`"1"`..`"3"`, `"s"`, `"z"`). Callers skip this for `"0"`. Debug info is
preserved by the default pipeline, so the optimized IR still carries DWARF for
the subsequent `.so` creation.
"""
function _optimize_ir_libllvm(in_ll::String, out_ll::String, opt_level::String)::Bool
    try
        LLVM.Context() do _
            mod = parse(LLVM.Module, read(in_ll, String))
            # Host TargetMachine supplies TTI so target-aware passes in the
            # default pipeline (vectorization cost models, etc.) run correctly.
            tm = LLVM.JITTargetMachine()
            LLVM.run!("default<O$opt_level>", mod, tm)
            open(out_ll, "w") do io
                print(io, string(mod))
            end
        end
        return isfile(out_ll)
    catch e
        @debug "LLVM.jl in-process opt failed" exception=(e, catch_backtrace())
        return false
    end
end
