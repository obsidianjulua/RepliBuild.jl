# Compiler/Ingest.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# `ingest_library`: wrapping a prebuilt library (experimental, C only).

"""
    ingest_library(config) -> String

BYOB ("bring your own build") path: skip the whole Clang/LLVM compile pipeline and
ingest a pre-built `.so` produced by upstream's own build system. Runs DWARF metadata
extraction on the binary and produces `compilation_metadata.json` next to a copy of
the library inside the project's output dir, so `wrap()` finds it where it expects.

Ingested libraries dispatch through Tier 3 (`ccall`) only — there's no LTO bitcode to
enable Tier 1 `llvmcall`, and no per-file IR for Tier 2 thunks.

Requires `config.ingest !== nothing` (set by a `[ingest]` section in replibuild.toml).
"""
function ingest_library(config::RepliBuildConfig)::String
    ingest = config.ingest
    ingest === nothing && error("ingest_library called without [ingest] section in config")

    println("RepliBuild | $(config.project.name) [ingest]")

    # Guard both entry paths: RepliBuild.ingest() warns at scaffold time, but a
    # hand-written [ingest] TOML lands here directly. The C++ API surface of an
    # ingested binary is not supported — dialect marshalling/thunks only exist
    # in the source-build pipeline (issue #4: the generated C++ wrappers were
    # unusable and the user had no signal why).
    if config.wrap.language == :cpp
        @warn """
        Ingest mode with language=\"cpp\": the C++ API surface (classes, methods, templates,
        virtual dispatch) of an ingested binary is NOT supported — at best the extern \"C\"
        surface will be usable. Build from source (discover/build/wrap) for C++ libraries,
        or ingest a C API variant with language=\"c\"."""
    end

    start_time = time()

    src_lib = isabspath(ingest.library) ? ingest.library : abspath(joinpath(config.project.root, ingest.library))
    if !isfile(src_lib)
        error("Ingest library not found: $src_lib")
    end

    # Cheap DWARF presence check. It gates `extract_compilation_metadata`, which
    # would otherwise emit a wrapper full of untyped void* signatures on a
    # stripped library — so it must agree with what extraction can actually read,
    # and extraction is GNU readelf and nothing else (see the note on
    # `extract_dwarf_return_types` for why the llvm-dwarfdump fallback there was
    # removed: it parsed a valid dump into zero functions and shipped guesses).
    #
    # This check claimed to "mirror the tool order" and did not. It carried an
    # llvm-dwarfdump fallback the extractor does not have — a gate more
    # permissive than the thing it gates — and that fallback was UNREACHABLE
    # besides: it sat in a `catch`, but `BuildBridge.execute` never throws
    # (`_run_command_impl` returns `("Error: …", 1)` for every exception,
    # including a missing binary). So it never ran once, and the only thing it
    # did was make two derivations of one fact disagree on paper. Removed.
    #
    # The three outcomes are now distinguished, because they need different
    # answers from the user and the old code collapsed all of them into
    # "rebuild with -g".
    dumper = _dwarf_dumper()
    dumper === nothing && error(_no_dwarf_dumper_error())

    (sections, sections_code) = BuildBridge.execute(dumper.tool, [dumper.sections, src_lib])
    if sections_code != 0
        # The container could not be opened. This USED to be the PE case as
        # well — the gate ran `readelf -S`, readelf is ELF-only, and a
        # mingw-w64 .dll carrying perfectly good DWARF was refused for its
        # container rather than its debug info. `_dwarf_dumper` now hands back
        # GNU objdump on Windows, which reads PE/COFF, so a .dll gets past here
        # and is parsed by the same code path as an ELF .so.
        error("""
            $(dumper.tool) cannot read $src_lib as an object file.
            RepliBuild reads DWARF through GNU binutils, which handles ELF and
            PE/COFF. A file it cannot open is either not an object file or is a
            container binutils does not support (e.g. Mach-O).
            $(dumper.tool) said: $(strip(sections))""")
    end
    if !occursin(".debug_info", sections)
        error("No DWARF debug info found in $src_lib — rebuild upstream with -g (or pass a debug build)")
    end

    # Copy the .so into output_dir under the name wrap() expects, so the existing
    # wrapper-generation pipeline (which looks at joinpath(output_dir, lib_name))
    # finds it without modification.
    output_dir = get_output_path(config)
    mkpath(output_dir)
    dst_lib = joinpath(output_dir, get_library_name(config))
    if abspath(src_lib) != abspath(dst_lib)
        cp(src_lib, dst_lib; force=true, follow_symlinks=true)
    end

    # Merge ingest.headers into compile.include_dirs so extract_compilation_metadata
    # can find headers for noexcept scanning + downstream Clang.jl type extraction.
    if !isempty(ingest.headers)
        merged_includes = unique(vcat(config.compile.include_dirs, ingest.headers))
        config = with_include_dirs(config, merged_includes)
    end

    # No source files in ingest mode — extract_compilation_metadata tolerates an empty
    # vector (the C++ noexcept scan iterates include_dirs independently).
    save_compilation_metadata(config, String[], dst_lib)

    elapsed = round(time() - start_time, digits=2)
    println("  done: $(elapsed)s")

    return dst_lib
end
