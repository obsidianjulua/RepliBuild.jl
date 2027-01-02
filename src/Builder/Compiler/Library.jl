# Compiler/Library.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# Linked IR -> shared library or executable: `create_library`, its link flags,
# the bundled linker, the export rewrites, the load check, `create_executable`.

"""
    _bundled_linker(language) -> Union{String,Nothing}

The linker the C bucket's final link runs instead of the system's: `ld.lld`
from LLD_unified_jll, as `Tools` resolved it, or `nothing` for "whatever the
clang driver finds" (`ld` on PATH).

Bundled only where the whole of it is: the C bucket (its clang is the JLL's,
at the same LLVM as this LLD, and the driver starts the linker in the clang's
own environment, which is what lets LLD find its libLLVM), on Linux, when the
JLL clang is the compiler and `Tools` took the JLL's copy or an explicit
`REPLIBUILD_TOOL_LD_LLD`. A C++ build links with the system toolchain it
compiles with. `REPLIBUILD_TOOLS=system` means the system's default linker,
not an `ld.lld` that happens to be on PATH.

The driver still supplies the C runtime's start files and libraries from the
system: a linker is not a sysroot.
"""
function _bundled_linker(language::Symbol; jll_clang::Function = _jll_clang)::Union{String,Nothing}
    language == :c || return nothing
    Sys.islinux() || return nothing
    jll_clang() === nothing && return nothing
    r = Tools.resolve("ld.lld")
    r.source === :override && return r.path
    # `system` is the driver's own linker whether or not an ld.lld is
    # installed: under that order `Tools` falls back to the JLL's copy where
    # PATH has none, and that fallback is not what was asked for here.
    return (Tools.order() === :jll && r.source === :jll) ? r.path : nothing
end

"The driver flag that selects `_bundled_linker`, or nothing."
function _bundled_linker_flags(config::RepliBuildConfig)::Vector{String}
    lld = _bundled_linker(config.wrap.language)
    return lld === nothing ? String[] : ["--ld-path=" * lld]
end

# =============================================================================
# BINARY CREATION: IR → Shared Library / Executable
# =============================================================================

"""
    _pe_export_intent(ir_files) -> (; saw_shim, saw_foreign_export)

Who, if anyone, asked for an explicit PE export.

On PE a DLL keeps mingw's auto-export only while NOTHING is explicitly
exported; one `dllexport` anywhere switches the whole image to explicit-only.
`generate_macro_shims` emits `__declspec(dllexport)` on Windows — it has to, or
no shim reaches the export directory — which makes RepliBuild capable of
erasing the API of a library that exports nothing of its own. This is the
question that decides.

Read off the IR rather than guessed: `dllexport` is a linkage specifier LLVM
prints on the defining line, beside the symbol name, so one pass settles both
"is anything exported" and "is it only ours". Covers the LTO path too, where
every TU has already been merged into one module and a filename test would not.
"""
function _pe_export_intent(ir_files::Vector{String})
    saw_shim = false
    saw_foreign_export = false
    for f in ir_files
        isfile(f) || continue
        # Not `eachline(f)`: that closes the file only once exhausted, so the early
        # return below left it open, and on Windows an open handle blocks deletion.
        io = open(f)
        try
            for line in eachline(io)
                # The macro shims, the thread-local accessors and the
                # ownership unit's functions are ours.
                is_shim = occursin("replibuild_shim_", line) || occursin("replibuild_tls_", line) ||
                          occursin("replibuild_own_", line) || occursin("replibuild_over", line)
                is_shim && (saw_shim = true)
                if occursin("dllexport", line) && !is_shim
                    saw_foreign_export = true
                end
                (saw_shim && saw_foreign_export) &&
                    return (; saw_shim, saw_foreign_export)
            end
        finally
            close(io)
        end
    end
    return (; saw_shim, saw_foreign_export)
end

"""
    _is_source_location_exhaustion(output) -> Bool

True when clang refused the translation unit because its `SourceLocation` space
ran out. Matched on the diagnostic rather than on a size threshold: the budget
is consumed by DEBUG LOCATIONS, not bytes, so two modules of the same size can
land either side of it depending on how much `-g` detail they carry. A
threshold would be a guess; this is the compiler's own answer.
"""
function _is_source_location_exhaustion(output::AbstractString)::Bool
    return occursin("ran out of source locations", output) ||
           occursin("translation unit is too large", output)
end

"""
    _assert_debug_info_kept(tool_output, stage)

Fail the build when an LLVM tool reports that it dropped a module's debug info.

LLVM verifies debug metadata when it reads IR, and on a failure it prints
`warning: ignoring invalid debug info in <file>`, strips every `!dbg` from that
module, and carries on with exit 0. DWARF is the source of truth for the wrapper,
so every function from that file then wraps from an inferred signature: wrong
types, no error. It happens when IR from one LLVM is read by a newer one with
stricter rules (JLL clang 18 IR into LLVM 23's llvm-link).
"""
function _assert_debug_info_kept(tool_output::AbstractString, stage::AbstractString)
    dropped = [strip(m.captures[1]) for m in eachmatch(r"ignoring invalid debug info in (.+)", tool_output)]
    isempty(dropped) && return nothing
    head = join(first(split(tool_output, '\n'), 6), "\n  ")
    error("""
          $stage dropped the debug info of $(length(dropped)) module(s):
            $(join(dropped, "\n            "))
          Their functions would wrap from inferred signatures (wrong types, no
          error). The IR was produced by a different LLVM than the one reading it;
          every translation unit of a package must come from one toolchain.
          $head""")
end

"""
    _codegen_opt_flags(config) -> Vector{String}

Optimization flags for turning IR into machine code (`create_library` and its
per-TU fallback). The IR is already optimized — per TU by `[compile] flags`, then
linked and run through opt at `[link] optimization_level` — so clang gets that
same `-O` for instruction selection and register allocation, with
`-disable-llvm-passes` so the IR pipeline is not run a second time.

With no `-O` at all, clang compiled optimized IR with the `-O0` backend: FastISel
and the fast register allocator, i.e. spill-heavy code in every shipped library,
and on LLVM 23 a backend crash ("Cannot emit physreg copy instruction") in
llama.cpp's `llama_kv_cache::find_slot` on Windows.
"""
_codegen_opt_flags(config::RepliBuildConfig) =
    ["-O$(config.link.optimization_level)", "-Xclang", "-disable-llvm-passes"]

"""
    _reproducible_link_flags(; windows = Sys.iswindows()) -> Vector{String}

Linker flags under which the same inputs link to the same bytes. Every link of
something RepliBuild ships passes them: `create_library`, `create_executable` and
the AOT thunks library.

A PE image holds its link time twice, in the COFF file header and in the debug
directory, which lld writes whenever the image has debug info (its `.buildid`
record). lld fills both from the clock, so every relink of unchanged IR gave a
different DLL, and with it a different `LIBRARY_SHA`: the wrapper of a rebuilt,
unchanged package differed from the last one in that line alone.
`--no-insert-timestamp` writes 0 there, in lld's MinGW driver and in GNU ld's PE
port (lld-link's `/Brepro` writes a hash of the image instead, and GNU ld has no
such option). The build ID itself is a hash of the image without those fields, so
it already repeated.

ELF has no link time. A build ID, when the linker writes one, is a hash of the
output, so it repeats too.
"""
_reproducible_link_flags(; windows::Bool = Sys.iswindows()) =
    windows ? ["-Wl,--no-insert-timestamp"] : String[]

"""
    _self_binding_link_flags(; windows = Sys.iswindows()) -> Vector{String}

Linker flags that bind a library's references to its own exported symbols to
its own definitions. Every library `create_library` links passes them.

On ELF a library's call to its own exported function goes through the PLT, and
a load of its own exported global through the GOT, and the dynamic linker
resolves both through the process: the global scope first, then the library.
So a library loaded earlier that exports the same name takes the reference
(symbol interposition). Julia loads its own `libz.so.1` at startup, and the
Hub's zlib called Julia's `gzclose_w`, `deflate`, `inflate` and `deflateEnd`
from its own code (`LD_DEBUG=bindings` names the file each symbol bound to):
its `gzclose` handed Julia's zlib a `gz_state` the other zlib laid out, and the
process died of heap corruption. `-Bsymbolic` sets `DF_SYMBOLIC`, under which
the dynamic linker searches the library itself first, so the wrapped library
is one self-contained copy of its code and state, the same copy a Tier 1 slice
binds through the `__rb_` aliases and the wrapper reaches through `dlsym` and
`cglobal`. Nothing RepliBuild builds is linked against by an executable, so
there is no copy relocation for the data half of `-Bsymbolic` to split.

A PE image has no such thing to prevent: a DLL's own calls and loads never go
through its import table, so Windows binds a DLL to itself already.
"""
_self_binding_link_flags(; windows::Bool = Sys.iswindows()) =
    windows ? String[] : ["-Wl,-Bsymbolic"]

"""
    _compile_ir_to_objects(config, ir_files, compiler) -> Vector{String}

Compile each IR module to its own object file, in parallel. Each `clang -c` is
a separate process with a fresh `SourceManager`, which is the entire point —
the source-location budget resets per file.

Objects land beside the IR under `build/obj/` and are reused when newer than
their input, so a re-link after an unrelated change does not recompile all of
them. A failure names the file rather than the whole batch.
"""
function _compile_ir_to_objects(config::RepliBuildConfig, ir_files::Vector{String},
                                compiler::String)::Vector{String}
    obj_dir = joinpath(get_build_path(config), "obj")
    mkpath(obj_dir)

    objs = [joinpath(obj_dir, string(basename(f), ".o")) for f in ir_files]
    todo = [i for i in eachindex(ir_files)
            if !isfile(objs[i]) || mtime(objs[i]) < mtime(ir_files[i])]

    if isempty(todo)
        println("  objects: $(length(objs)) up to date")
        return objs
    end
    println("  objects: compiling $(length(todo)) of $(length(objs)) " *
            "(reusing $(length(objs) - length(todo)))")

    failures = Tuple{String,String}[]
    lk = ReentrantLock()
    done = Threads.Atomic{Int}(0)
    # One process per input, bounded by the thread count. These are external
    # processes, so the concurrency that matters is how many clangs are resident
    # at once — each carries a whole module's debug info.
    asyncmap(todo; ntasks=max(1, Sys.CPU_THREADS)) do i
        (out, code) = _clang_for_c_bucket(compiler, vcat(["-c", "-fPIC"], _codegen_opt_flags(config),
                                                         [ir_files[i], "-o", objs[i]]))
        n = Threads.atomic_add!(done, 1) + 1
        if code != 0
            lock(lk) do
                push!(failures, (ir_files[i], out))
            end
        elseif n % 100 == 0 || n == length(todo)
            println("  objects: $n/$(length(todo))")
        end
        nothing
    end

    if !isempty(failures)
        (f, out) = first(failures)
        error("""
        Per-TU object compilation failed for $(length(failures)) of $(length(todo)) file(s).
        First failure: $f
        $(join(last(split(out, '\n'), 20), "\n"))""")
    end
    return objs
end

# =============================================================================
# libc++ MEMBERS THE STL PATH BINDS MUST BE EXPORTED
# -----------------------------------------------------------------------------
# libc++ 23 opens every `std` namespace block with
#
#   #pragma clang attribute _LibcxxExplicitABIAnnotations.push(
#     __attribute__((__exclude_from_explicit_instantiation__,
#                    __visibility__("hidden"), __abi_tag__(...))), apply_to = function)
#
# (`__configuration/namespace.h`). Every libc++ function without an explicit
# annotation is therefore hidden: on COFF too, where the per-platform
# `_LIBCPP_HIDDEN` is empty, and with no macro to opt out
# (`_LIBCPP_DISABLE_VISIBILITY_ANNOTATIONS` does not reach the pragma). On MinGW
# clang turns hidden into a `-exclude-symbols:` linker directive, so
# `std::vector<int>::vector()` was a `T` in nm and absent from the DLL's export
# directory. The STL thunks could not bind it, the JIT module failed, and every
# Tier-2 function of the library went with it. stl_test: 513 exports and 28/28
# on LLVM 22; 222 exports on LLVM 23, every STL call "Symbol not found".
#
# So, for packages that bind STL members, hidden libc++ definitions are made
# default visibility in the IR before codegen, which is the export table LLVM 22
# produced. Only `define` lines of `std::__N` names change: a package's own
# `-fvisibility=hidden`, clang's helpers (`__clang_call_terminate`) and
# function-local entities (`_ZZ…`) keep their visibility.
# =============================================================================

"A hidden function definition in libc++'s versioned namespace (`std::__1`, `__2`, …)."
const _LIBCXX_HIDDEN_DEFINE = r"^define ((?:\w+ )*?)hidden ([^@]*@_ZN[rVK]*[RO]?St3__[0-9])"

_maybe_hidden_define(line::AbstractString) =
    startswith(line, "define ") && occursin("hidden", line)

"True if the IR file holds at least one hidden libc++ definition. Stops at the first."
function _has_hidden_libcxx(path::String)
    open(path) do io
        for line in eachline(io)
            _maybe_hidden_define(line) && occursin(_LIBCXX_HIDDEN_DEFINE, line) && return true
        end
        return false
    end
end

"""
    _unhide_libcxx_ir(files, out_dir) -> (files_out, n)

Copies of the IR `files` with every hidden libc++ function definition made default
visibility, written to `out_dir`, and how many definitions changed. A file with
none is returned as itself and not copied. A copy at least as new as its input is
reused, which keeps `_compile_ir_to_objects`'s mtime reuse working on the per-TU
fallback. Every other line is copied byte for byte.
"""
function _unhide_libcxx_ir(files::Vector{String}, out_dir::String)
    out = String[]
    total = 0
    for f in files
        dst = joinpath(out_dir, basename(f))
        if isfile(dst) && mtime(dst) >= mtime(f)
            push!(out, dst)
            continue
        end
        if !_has_hidden_libcxx(f)
            push!(out, f)
            continue
        end
        mkpath(out_dir)
        n = 0
        open(f) do src
            open(dst, "w") do io
                for line in eachline(src; keep=true)
                    if _maybe_hidden_define(line)
                        rewritten = replace(line, _LIBCXX_HIDDEN_DEFINE => s"define \1\2")
                        rewritten == line || (n += 1)
                        line = rewritten
                    end
                    write(io, line)
                end
            end
        end
        total += n
        push!(out, dst)
    end
    return (out, total)
end

"""
    _stl_exportable_ir(config, files) -> Vector{String}

`files`, with libc++'s hidden members made exportable when the package binds STL
members, i.e. C++ with `[types] templates`. Nothing else asks a thunk to call
libc++ by name, so every other package keeps the export table it had.
"""
function _stl_exportable_ir(config::RepliBuildConfig, files::Vector{String})
    (config.wrap.language == :c || isempty(config.types.templates)) && return files
    (out, n) = _unhide_libcxx_ir(files, joinpath(get_build_path(config), "libcxx_exported"))
    n > 0 && println("  link: $n libc++ member(s) made exportable for $(_types_table(config)) templates")
    return out
end

"""
Create shared library from LLVM IR. Returns path to the library file.

`per_tu_ir` is the UNMERGED per-translation-unit IR list, used only if clang
refuses the (usually merged) `ir_files` for running out of source locations —
see the fallback inside. Callers that already hold that list should pass it;
without it the fallback cannot run, because splitting a merged module is not
possible after the fact.

`extra_link_args` go on the link line after `[link] link_libraries`, on every
attempt. The graph build passes a target's own link inputs there (absolute
library paths and linker flags the build system resolved, which `-l` cannot
spell), its relative rpaths and, on Windows, its import library.
"""
function create_library(config::RepliBuildConfig, ir_files::Union{String,Vector{String}},
                        lib_name::String=""; per_tu_ir::Vector{String}=String[],
                        extra_link_args::Vector{String}=String[])
    # Create shared library

    # Normalize to vector
    files = ir_files isa String ? [ir_files] : ir_files
    for f in files
        if !isfile(f)
            error("IR file not found: $f")
        end
    end

    # The last point before codegen turns libc++'s hidden visibility into
    # `-exclude-symbols:` (see _LIBCXX_HIDDEN_DEFINE).
    files = _stl_exportable_ir(config, files)

    # The forced inline constructors (`generate_inline_constructors`) are inline
    # members, hidden under `-fvisibility=hidden` like any other; they must
    # reach the dynamic table (ELF) or the export directory (PE). On PE the
    # export intent is read BEFORE the rewrite adds our own `dllexport`, so a
    # library that relied on auto-export keeps it (below).
    forced = _forced_constructor_symbols(config)
    # ...and so are the functions `[types] instantiate` names
    # (`generate_instantiated_functions`): inline definitions, hidden under
    # `-fvisibility=hidden` like the forced ones, made exportable the same way
    # and asking for the same export terms on PE.
    union!(forced, _instantiated_symbols(config))
    # ...and the members `[types] templates` instantiates explicitly that the
    # compile hid (`record_template_instance_symbols!`): the templates unit's
    # `weak_odr hidden` definitions, on the same terms.
    union!(forced, _template_instance_symbols(config))
    # The thread-local accessor unit (step 4c) is in this link when its file
    # exists: `compile_project` removes it before the first.
    tls_unit = isfile(_tls_unit_path(config))
    # ...and so is the ownership unit (step 4d), whose functions are
    # `dllexport` too.
    own_unit = isfile(_own_unit_path(config))
    pe_intent = (Sys.iswindows() && (!isempty(config.wrap.macros) || !isempty(forced) || tls_unit || own_unit)) ?
                _pe_export_intent(files) : nothing
    if !isempty(forced)
        (files, n) = _forced_exportable_ir(files, forced, joinpath(get_build_path(config), "ctors_exported");
                                           pe = host_record_abi() == :win64)
        n > 0 && println("  link: $n forced inline definition(s) made exportable")
    end

    # Determine library name
    if isempty(lib_name)
        lib_name = get_library_name(config)
    end

    # Output path
    output_dir = get_output_path(config)
    mkpath(output_dir)
    lib_path = joinpath(output_dir, lib_name)

    # Compile IR to shared library.
    #
    # `cmd_tail` is everything after the inputs, kept separate because the
    # inputs can be swapped for per-TU objects on the source-location fallback
    # below, or for a response file, and every other flag must be identical
    # across both attempts.
    cmd_head = [
        "-shared",  # Create shared library
        "-fPIC",    # Position independent code
        _codegen_opt_flags(config)...,   # codegen at the link level, IR passes off
        _reproducible_link_flags()...,   # same IR, same bytes: no PE link time
        _self_binding_link_flags()...,   # its own symbols are its own, whatever loaded first
        _bundled_linker_flags(config)...,  # the C bucket links with the bundled LLD
    ]
    cmd_tail = ["-o", lib_path]

    # A dllexport ANYWHERE turns mingw's auto-export off for the WHOLE image,
    # and the macro-shim TU carries one on Windows now. For a library that
    # exports nothing explicitly and relies on that default, ours alone would
    # therefore ERASE its API: measured on a two-function probe DLL, the export
    # table went from {lib_a, lib_b, shim} to {shim}. `--export-all-symbols` is
    # what the auto-export default expands to, so asking for it back reproduces
    # exactly the set the link would have produced anyway — the CRT stays out,
    # excluded by ld's own list, which is the property _pe_exported_names
    # depends on.
    #
    # Only when WE are the ones introducing the dllexport. A library that
    # already exports explicitly (pcre2, via PCRE2_EXP_DECL) keeps the surface
    # it chose and the shims simply join it; forcing the flag there would
    # publish every internal symbol instead.
    #
    # Gated on `wrap.macros` before the scan, not just on Windows:
    # `_pe_export_intent` reads every line of every IR file, and with no macros
    # configured there is no shim to find — 36 MB of pcre2 IR walked on every
    # link to conclude nothing. `generate_macro_shims` emits RB_SHIM_EXPORT
    # functions only for macros, so the two cannot disagree about whether a shim
    # exists. Its file with `[wrap] shim_defines` alone exports nothing itself,
    # and the auto-export default publishes the implementation it compiles.
    #
    # The forced inline constructors are ours too (`_forced_exportable_ir`
    # marks them `dllexport` on PE), so they ask for the flag on the same
    # terms as the shims, and so do the thread-local accessors
    # (`_tls_unit_text`), which `_pe_export_intent` counts as shims.
    if pe_intent !== nothing && (pe_intent.saw_shim || !isempty(forced)) && !pe_intent.saw_foreign_export
        push!(cmd_tail, "-Wl,--export-all-symbols")
    end

    # Add library search paths — AND an rpath for each.
    #
    # `-L` alone answers "where do I find this at LINK time" and says nothing
    # about load time. For a distro library on the default search path that gap
    # never shows; for a library built by another Hub package it is the whole
    # problem, and it fails in the worst possible way — silently, against the
    # wrong copy.
    #
    # Measured: link a .so against packages/glfw/julia/libglfw.so with
    # `-L<dir> -lglfw` and the recorded DT_NEEDED is the bare `libglfw.so`
    # (RepliBuild's output carries no SONAME), so `ldd` resolves it to
    # /usr/lib/libglfw.so — the distro copy, not the one just linked. The build
    # succeeds, the symbols match, and the process ends up with two copies of a
    # library whose state is process-global.
    #
    # So every directory named for linking is also named for loading. `$ORIGIN`
    # comes first so a vendored `lib/` directory (the examples/ layout) resolves
    # siblings without an absolute path; RepliBuild already bakes absolute paths
    # into the wrapper's LIBRARY_PATH, so the rest are consistent with that.
    if !isempty(config.link.link_dirs) && !Sys.iswindows()
        push!(cmd_tail, "-Wl,-rpath,\$ORIGIN")
    end
    for dir in config.link.link_dirs
        push!(cmd_tail, "-L$dir")
        # PE has no RUNPATH; mingw's ld warns and ignores -rpath.
        Sys.iswindows() || push!(cmd_tail, "-Wl,-rpath,$(abspath(dir))")
    end

    # Add link libraries
    for lib in config.link.link_libraries
        push!(cmd_tail, "-l$lib")
    end
    append!(cmd_tail, extra_link_args)

    compiler = config.wrap.language == :c ? "clang" : "clang++"
    # `files` is one merged module unless llvm-link declined to merge, and then it
    # is every translation unit: a response file past the command-line limit.
    rsp_path = joinpath(get_build_path(config), lib_name * ".rsp")
    cmd_args = _args_with_response_file(cmd_head, files, cmd_tail, rsp_path)
    (output, exitcode) = _clang_for_c_bucket(compiler, cmd_args)
    _assert_debug_info_kept(output, "clang (IR -> library)")

    # ── Source-location fallback ─────────────────────────────────────────────
    # Clang re-parses the linked module as ONE translation unit and allocates a
    # `SourceLocation` per debug location. That counter is a 32-bit offset, so a
    # merged `-g -fstandalone-debug` module big enough exhausts it:
    #
    #   fatal error: translation unit is too large for Clang to process:
    #   ran out of source locations
    #
    # Hub onednn hits it at 3.9 GB of linked IR / 21.4M metadata records; the
    # same path ships llamacpp at 519 MB. It is NOT a parallelism limit — the
    # 779 TUs already compiled to IR across every thread — it is one process's
    # budget for source locations.
    #
    # So give each input its own process, which resets that budget: `clang -c`
    # per IR file, then link the objects. Passing the IR VECTOR to one
    # `clang -shared` is not a fix and must not be mistaken for one — that is
    # what the call above already does when llvm-link declines to merge, and it
    # is still a single SourceManager.
    #
    # Debug info is kept. Stripping it to make the module fit would produce a
    # .so the wrapper cannot read, which is the wrong trade at any size.
    if exitcode != 0 && _is_source_location_exhaustion(output)
        # Prefer the unmerged per-TU list when the caller supplied one: `files`
        # here is usually the single merged module, and splitting THAT is not
        # possible — the whole point is to never hand clang the merge.
        split_inputs = _stl_exportable_ir(config, !isempty(per_tu_ir) ? per_tu_ir : files)
        if length(split_inputs) <= 1
            error("""
            Library creation failed: clang ran out of source locations, and there
            is no per-translation-unit IR to fall back to.

            The merged module is too large for one clang process to parse, and
            splitting requires the unmerged .ll files. compile_project passes
            them as `per_tu_ir`; a direct create_library call must do the same.
            $output""")
        end
        @info "link: clang ran out of source locations on the merged module — " *
              "recompiling $(length(split_inputs)) translation unit(s) separately"
        objs = _compile_ir_to_objects(config, split_inputs, compiler)
        cmd_args = _args_with_response_file(cmd_head, objs, cmd_tail, rsp_path)
        (output, exitcode) = _clang_for_c_bucket(compiler, cmd_args)
    end

    if exitcode != 0
        error("Library creation failed: $output")
    end

    if !isfile(lib_path)
        error("Library file not created: $lib_path")
    end

    _assert_library_resolves(lib_path; preload = _link_dir_dlls(config))

    size_mb = round(filesize(lib_path) / 1024 / 1024, digits=2)
    println("  link: $lib_name ($size_mb MB)")

    return lib_path
end

"""
    _assert_library_resolves(lib_path)

Fail the BUILD if the freshly linked `.so` has a symbol nothing can resolve.

`ld -shared` does not require every reference to be satisfied — that is what
makes `DT_NEEDED` linking work — so a missing translation unit produces a
library that links clean, reports success, and wraps normally. It then dies
much later and much further from the cause. Generated wrappers dlopen with
`RTLD_LAZY`, so the failure does not even surface at wrapper load: it surfaces
at the first call to whichever function happened to need the missing symbol.

Found on llama.cpp, where excluding `ggml-backend-dl.cpp` (its name implies a
`GGML_BACKEND_DL` guard that does not exist) left `dl_load_library`,
`dl_get_sym` and `dl_error` undefined. The build printed a 47 MB library and a
success line.

`RTLD_NOW` binds everything eagerly, so the loader itself does the check and
names the first offending symbol.

**The load is made in a process of its own** (2026-12-02,
`_load_check_verdict`), never in the one that builds. A load runs the
library's static initializers, and the session that builds a library goes on
to load its wrapper: the same file a second time, which a library may refuse
(ggml's initializer asserts that its terminate handler was not installed
already; `test/single_load_test` ends the process). A child also turns a
library whose initializer crashes into a build error with the loader's
output, where it used to end the build.

Where no child can be started the check is skipped with a warning: it is an
early diagnosis, and a library it would have refused fails at the wrapper's
first use instead.
"""
function _assert_library_resolves(lib_path::AbstractString; preload::Vector{String}=String[],
                                  timeout::Real = 300)
    # `preload`: the link-dir DLLs a wrapper opens first on Windows
    # (`_link_dir_dlls`); the probe has to see the process the wrapper will.
    (verdict, detail) = _load_check_verdict(lib_path, preload; timeout = timeout)
    verdict === :ok && return nothing
    if verdict === :not_run
        @warn "link: the load check of $(basename(lib_path)) could not run, so unresolved symbols " *
              "would show at the wrapper's first use" reason = detail
        return nothing
    end
    verdict === :preload && error("link: a library $(basename(lib_path)) needs loaded first would not load: $detail")
    verdict === :refused && error(_load_failure_message(lib_path, detail))
    # :died or :timed_out: the loader never answered.
    error("""
    link: loading $(basename(lib_path)) $(verdict === :timed_out ?
        "did not finish in $(round(Int, timeout)) s" : "ended the process that loaded it")
      $(lib_path)
    A static initializer of the library, or of a library it depends on, did
    this: the loader had resolved the file and was running its start-up code.
    A wrapper would meet the same at `using`.
    $(isempty(strip(detail)) ? "" : "What the process printed:\n" * detail)""")
end

# What the child runs: plain Julia, nothing of RepliBuild's. On Windows the
# loader shows a modal box for a file that is not an image, and a process
# Julia started waits behind it; the error mode makes that an error the open
# returns (`JLCSLibrary.dlopen_quiet`'s reason, set for the whole process).
# It opens the library as the wrapper will (`LibraryOpen`), but for `RTLD_NOW`.
const _LOAD_CHECK_SCRIPT = replace(raw"""
const Libdl = Base.Libc.Libdl
Sys.iswindows() && ccall((:SetErrorMode, "kernel32"), UInt32, (UInt32,), 0x8001)
say(tag, text) = (println("RB_LOAD_CHECK ", tag); print(text); println(); flush(stdout))
for p in ARGS[2:end]
    try
        Libdl.dlopen(p, FLAGS_OF_A_PRELOAD)
    catch e
        say("preload", p * ": " * sprint(showerror, e))
        exit(0)
    end
end
try
    Libdl.dlopen(ARGS[1], FLAGS_OF_THE_LIBRARY)
catch e
    say("refused", sprint(showerror, e))
    exit(0)
end
say("ok", "")
""", "FLAGS_OF_A_PRELOAD" => LibraryOpen.inline(:process; now = true),
     "FLAGS_OF_THE_LIBRARY" => LibraryOpen.inline(:own; now = true))

"""
    _load_check_verdict(lib_path, preload; timeout) -> (Symbol, String)

Load `lib_path` (`RTLD_NOW | RTLD_LOCAL`, after `preload` opened globally) in
a child process, and what came of it:

- `:ok`: it loaded;
- `:refused`: the loader refused it, with the loader's message;
- `:preload`: one of `preload` would not load, with its message;
- `:died`: the process ended before the loader answered, with its output;
- `:timed_out`: it was still loading after `timeout` seconds;
- `:not_run`: no child process could be started, with the reason.

The verdict is the line the child prints, not how it ended: a library whose
destructors fail at exit did load.
"""
function _load_check_verdict(lib_path::AbstractString, preload::Vector{String}=String[]; timeout::Real = 300)
    out = tempname()
    cmd = `$(Base.julia_cmd()) --startup-file=no --history-file=no -e $(_LOAD_CHECK_SCRIPT) $(String(lib_path)) $preload`
    proc = try
        open(out, "w") do io
            run(pipeline(ignorestatus(cmd); stdin = devnull, stdout = io, stderr = io); wait = false)
        end
    catch e
        rm(out; force = true)
        return (:not_run, sprint(showerror, e))
    end
    timed_out = timedwait(() -> process_exited(proc), float(timeout); pollint = 0.05) === :timed_out
    timed_out && kill(proc, Base.SIGKILL)
    wait(proc)
    text = try
        read(out, String)
    catch
        ""
    finally
        rm(out; force = true)
    end
    return _load_check_reading(text, timed_out)
end

"What the load check's child said: its verdict line and what follows it, or that it never gave one."
function _load_check_reading(text::AbstractString, timed_out::Bool)
    m = match(r"^RB_LOAD_CHECK (ok|refused|preload)\r?\n"m, text)
    m === nothing && return (timed_out ? :timed_out : :died, String(strip(text)))
    detail = String(strip(text[(m.offset + ncodeunits(m.match)):end]))
    return (Symbol(m.captures[1]), detail)
end

"""
    _load_failure_message(lib_path, loader_msg) -> String

Why the freshly linked library would not load, from the loader's own message.
Unresolved symbols are the usual cause, but two Windows failures look the same
from here and need different fixes: an App Control policy (Smart App Control)
refusing a new unsigned DLL, and a DLL it imports that the loader cannot find.
Reporting either as "unresolved symbols" sent people to their TOML.
"""
function _load_failure_message(lib_path::AbstractString, loader_msg::AbstractString)::String
    name = basename(lib_path)
    if occursin("Application Control policy has blocked", loader_msg)
        return """
        Windows refused to load the library it just built: $name
          $loader_msg
        Smart App Control, or another App Control policy, blocks new unsigned
        binaries, and every library RepliBuild builds is one. Event 3077 in Event
        Viewer (Applications and Services Logs > Microsoft > Windows > CodeIntegrity
        > Operational) names the file. RepliBuild cannot sign what it builds;
        whether to change the policy is your decision."""
    end
    if occursin("The specified module could not be found", loader_msg)
        return """
        A library that $name imports could not be found:
          $loader_msg
        Windows looks for it beside the library and on PATH. A C++ library imports
        libc++.dll from C:\\msys64\\clang64\\bin, which must be on PATH; a
        [link] link_libraries DLL in [link] link_dirs is opened first by itself."""
    end
    return """
    Linked library has unresolved symbols: $name
      $loader_msg
    The link step succeeded — `ld -shared` permits undefined symbols —
    but nothing can supply these at load time. Usually a source file
    excluded in replibuild.toml that something still calls, or a
    missing entry in [link] link_libraries."""
end

"""
    _link_dir_dlls(config) -> Vector{String}

On Windows, the DLLs `[link] link_libraries` names inside `[link] link_dirs`, as
absolute paths (relative dirs against the project root); empty elsewhere.

PE has no RUNPATH. `-L../glfw/julia -lglfw` links imgui against the Hub glfw's
`libglfw.dll`, and then the loader cannot find it: "The specified module could
not be found". Windows does bind an import to a module already loaded under that
name, so opening these by absolute path before the library is the PE counterpart
of the rpath ELF gets, and keeps one copy of process-global state like glfw's.
"""
function _link_dir_dlls(config::RepliBuildConfig)::Vector{String}
    Sys.iswindows() || return String[]
    found = String[]
    for dir in config.link.link_dirs
        d = isabspath(dir) ? dir : joinpath(config.project.root, dir)
        for lib in config.link.link_libraries
            for cand in ("lib$lib.dll", "$lib.dll")
                p = normpath(joinpath(d, cand))
                if isfile(p)
                    push!(found, p)
                    break
                end
            end
        end
    end
    return unique(found)
end

"""
Create executable from LLVM IR.
Returns path to executable file.
"""
function create_executable(config::RepliBuildConfig, ir_files::Union{String,Vector{String}}, exe_name::String,
                          link_libraries::Vector{String}=String[],
                          lib_dirs::Vector{String}=String[])
    # Create executable

    files = ir_files isa String ? [ir_files] : ir_files
    for f in files
        if !isfile(f)
            error("IR file not found: $f")
        end
    end

    # Output path
    output_dir = get_output_path(config)
    mkpath(output_dir)
    exe_path = joinpath(output_dir, exe_name)

    # Compile IR to executable
    cmd_tail = vcat(["-o", exe_path], _reproducible_link_flags())

    # Add library directories
    for dir in lib_dirs
        push!(cmd_tail, "-L$dir")
    end

    # Add link libraries (config + additional)
    all_libs = vcat(config.link.link_libraries, link_libraries)
    for lib in all_libs
        push!(cmd_tail, "-l$lib")
    end

    compiler = config.wrap.language == :c ? "clang" : "clang++"
    cmd_args = _args_with_response_file(String[], files, cmd_tail,
                                        joinpath(get_build_path(config), exe_name * ".rsp"))
    (output, exitcode) = _clang_for_c_bucket(compiler, cmd_args)

    if exitcode != 0
        error("Executable creation failed: $output")
    end

    if !isfile(exe_path)
        error("Executable file not created: $exe_path")
    end

    # Make executable
    chmod(exe_path, 0o755)

    size_kb = round(filesize(exe_path) / 1024, digits=1)
    println("  link: $exe_name ($size_kb KB)")

    return exe_path
end

# IR keywords that may precede the type on a `define` line or the aliasee on an
# alias line: linkage, preemption, visibility, DLL storage, thread-local and
# unnamed_addr. `dllexport` is inserted after the last of them.
const _IR_GLOBAL_PREFIX_KEYWORDS = Set([
    "private", "internal", "available_externally", "linkonce", "weak", "common", "appending",
    "extern_weak", "linkonce_odr", "weak_odr", "external", "dso_local", "dso_preemptable",
    "default", "hidden", "protected", "dllimport", "dllexport", "thread_local", "localdynamic",
    "initialexec", "localexec", "unnamed_addr", "local_unnamed_addr"])

"""
    _export_global_line(line, symbols; pe) -> String

`line` with the definition or alias of a symbol in `symbols` made exportable:
`hidden` dropped, and on PE (`pe`) `dllexport` (with `dso_local`, which the
verifier asks of it) inserted after the leading keywords. Any other line, or a
symbol not in the set, comes back as it was.
"""
function _export_global_line(line::AbstractString, symbols::AbstractSet{String}; pe::Bool)
    s = String(line)
    is_define = startswith(s, "define ")
    is_alias = startswith(s, "@") && occursin(" alias ", s)
    (is_define || is_alias) || return s
    name = if is_define
        m = match(r"@((?:[\w\.\$]|\\[0-9a-fA-F]{2})+|\"[^\"]*\")\(", s)
        m === nothing ? nothing : m.captures[1]
    else
        m = match(r"^@((?:[\w\.\$]|\\[0-9a-fA-F]{2})+|\"[^\"]*\") = ", s)
        m === nothing ? nothing : m.captures[1]
    end
    name === nothing && return s
    strip(name, '"') in symbols || return s
    head_end = is_define ? 7 : findfirst(" = ", s).stop
    head = s[1:head_end]
    rest = s[head_end+1:end]
    toks = split(rest, ' '; limit = typemax(Int))
    i = 1
    while i <= length(toks) && toks[i] in _IR_GLOBAL_PREFIX_KEYWORDS
        i += 1
    end
    lead = String[t for t in toks[1:i-1] if t != "hidden"]
    if pe
        # The grammar's order: linkage, preemption, visibility, DLL storage,
        # thread-local, unnamed_addr. `dso_local` after the linkage keyword,
        # `dllexport` before anything of the last two groups.
        linkage_kw = ("private", "internal", "available_externally", "linkonce", "weak", "common",
                      "appending", "extern_weak", "linkonce_odr", "weak_odr", "external")
        tail_kw = ("thread_local", "localdynamic", "initialexec", "localexec",
                   "unnamed_addr", "local_unnamed_addr")
        if !("dso_local" in lead)
            k = findfirst(in(linkage_kw), lead)
            insert!(lead, k === nothing ? 1 : k + 1, "dso_local")
        end
        if !("dllexport" in lead)
            j = findfirst(in(tail_kw), lead)
            insert!(lead, j === nothing ? length(lead) + 1 : j, "dllexport")
        end
    end
    return head * join(vcat(lead, toks[i:end]), ' ')
end

"""
    _forced_exportable_ir(files, symbols, out_dir; pe) -> Vector{String}

Copies of the IR `files` with the forced constructors' definitions
(`symbols`: the `C1`/`C2`/`C3` names of the unit's rows) made exportable
(`_export_global_line`), written to `out_dir`; a file naming none is returned
as itself. Under `-fvisibility=hidden` (or `-fvisibility-inlines-hidden`) the
unit's definitions are hidden like any inline member, and a hidden definition
never reaches the dynamic table (`verify_wrap_surface` R2) or, on PE, the
export directory. The copy is rewritten on every link: its content depends on
the symbol set, not only on the input's mtime.
"""
function _forced_exportable_ir(files::Vector{String}, symbols::AbstractSet{String}, out_dir::String; pe::Bool)
    isempty(symbols) && return (files, 0)
    out = String[]
    total = 0
    # `_export_global_line` returns any line that is not the definition or alias
    # of a symbol in the set as it was, and finds the name with one set lookup.
    # (A scan of every symbol against every `define` line stood in front of it
    # as a filter and could only agree with it: 38 of the 80 seconds of Jolt's
    # second link, 2026-11-17.)
    for f in files
        # A file whose lines the rewrite would leave as they are is returned
        # as itself: a default-visibility build has nothing to change.
        changes = 0
        open(f) do io
            for line in eachline(io)
                _export_global_line(line, symbols; pe = pe) != line && (changes += 1)
            end
        end
        if changes == 0
            push!(out, f)
            continue
        end
        mkpath(out_dir)
        dst = joinpath(out_dir, basename(f))
        open(f) do src
            open(dst, "w") do io
                for line in eachline(src; keep = true)
                    body = chomp(line)
                    nl = line[lastindex(body)+1:end]
                    write(io, _export_global_line(body, symbols; pe = pe), nl)
                end
            end
        end
        total += changes
        push!(out, dst)
    end
    return (out, total)
end
