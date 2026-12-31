# Compiler/Project.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# `compile_project`: the build, end to end.

# =============================================================================
# HIGH-LEVEL COMPILATION
# =============================================================================

"""
Complete compilation workflow: discover sources, compile, link, create binary.
This is the main entry point for building a project.

With `staged`, a build that has work to do writes its set beside the output
directory (`OutputSets.start!`, `clean` as there), and `wrap` publishes it.
"""
function compile_project(config::RepliBuildConfig; staged::Bool=false, clean::Bool=false)
    # Everything below takes any language that is not C for C++. A Rust
    # project never gets here: `RustBuild.build_rust_project` builds it.
    config.rust === nothing ||
        error("compile_project: $(config.project.name) is a [rust] project, which cargo builds " *
              "(RustBuild.build_rust_project), not the C/C++ pipeline")
    println("RepliBuild | $(config.project.name)")

    start_time = time()

    # Which include folders give way to the system's is looked at once, here:
    # every compile and key below takes this answer.
    late_include_dirs(config; fresh = true)

    # The inputs this build is OF, hashed before anything reads them, and the
    # value saved at the end. Hashing again at the end recorded whatever was on
    # disk THEN: a file saved while the build ran (llama.cpp spends 18 minutes
    # in DWARF extraction) was recorded as built, and every later build said
    # "project unchanged" over a library compiled from the version before.
    project_hash = compute_project_hash(config)

    # Fast path: check project-level content hash cache
    if is_project_cache_valid(config; hash=project_hash)
        output_dir = get_output_path(config)
        lib_name = get_library_name(config)
        library_path = joinpath(output_dir, lib_name)
        elapsed = round(time() - start_time, digits=4)
        println("  cache: project unchanged ($(elapsed)s)")
        return library_path
    end

    # A miss: the marker goes before any artifact is touched. Kept, it is the
    # LAST successful build's hash, and a build that fails after the link (the
    # wrap-surface guard, the load check, DWARF extraction) leaves a new
    # library beside it. Reverting the change that broke the build restored
    # those inputs, the old hash matched, and the fast path returned the failed
    # build's library.
    rm(_project_hash_path(config); force=true)

    staged && (config = OutputSets.start!(config; clean=clean))

    # Get source files (from config or discovery)
    cpp_files = get_source_files(config)

    # ...and the headers `[compile] header_sources` names, compiled once as a
    # unit of their own beside them.
    cpp_files = generate_header_sources(config, cpp_files)

    # ...and the units the `[types]` section is compiled into.
    cpp_files = generate_type_units(config, cpp_files)

    # The forced-constructor sidecar belongs to THIS build's second link (step
    # 4b); a stale one must not shape the first. So does the thread-local
    # accessor unit (step 4c), whose presence `create_library` asks about.
    rm(_forced_symbols_path(config); force=true)
    rm(_tls_unit_path(config); force=true)
    rm(_own_unit_path(config); force=true)
    rm(_override_unit().unit_path(config); force=true)

    # Generate macro shims
    cpp_files = generate_macro_shims(config, cpp_files)

    # Guard: the shim TU must not have resolved any shim_header to a system copy
    # (a different-version collision would silently corrupt every [wrap.macros]).
    verify_shim_headers(config, joinpath(get_cache_path(config),
        "replibuild_shims.$(config.wrap.language == :c ? "c" : "cpp")"))

    if isempty(cpp_files)
        # Not "run discover() first": this is usually reached after discover
        # ran and found nothing, or after a git dependency failed to clone.
        @warn """No source files to compile for $(config.project.name).
        [compile] source_files is empty and the scan of $(config.project.root) found none.
        If the sources come from a [dependencies] entry, look above for
        "Failed to clone dependency". Otherwise add sources under the project and
        run RepliBuild.discover(path; force=true)."""
        return nothing
    end

    println("  sources: $(length(cpp_files))  includes: $(length(get_include_dirs(config)))")
    _announce_late_include_dirs(config)

    # Step 1: Compile C++ → IR
    ir_files = compile_to_ir(config, cpp_files)

    # The members the templates unit instantiates explicitly and the compile
    # hid, for every link of this build (`create_library`).
    record_template_instance_symbols!(config, cpp_files)

    # Step 2: Link & optimize IR
    output_name = config.project.name
    linked_ir = link_optimize_ir(config, ir_files, output_name)

    # Step 3: Create binary (library or executable)
    binary_path = if config.binary.type == :executable
        create_executable(config, linked_ir, config.project.name)
    else
        # `ir_files` is handed along as the per-TU fallback. link_optimize_ir
        # normally returns ONE merged module, and when that module is too big
        # for clang's SourceLocation space the only way through is to give each
        # translation unit its own process — which needs the unmerged list.
        create_library(config, linked_ir; per_tu_ir=ir_files)
    end

    # Step 4: Extract and save compilation metadata. `nounwind` is read off the
    # exact module(s) the binary was linked from — the one merged module, or the
    # per-TU list when llvm-link declined to merge.
    nounwind = _nounwind_definitions(linked_ir isa String ? [linked_ir] : linked_ir)
    # So is each definition's `byval` slot alignment (`_byval_definitions`).
    byval = _byval_definitions(linked_ir isa String ? [linked_ir] : linked_ir)
    # ...and which variables are thread-local (`_thread_local_definitions`).
    thread_locals = _thread_local_definitions(linked_ir isa String ? [linked_ir] : linked_ir)
    metadata_path = save_compilation_metadata(config, cpp_files, binary_path;
                                              nounwind=nounwind, byval=byval,
                                              thread_locals=thread_locals,
                                              linked_ir=_ir_list(linked_ir), unit_ir=ir_files)
    # Steps 4b, 4d and 4c (`run_generated_units!`): the units RepliBuild
    # writes and compiles into the library after this first link, each with a
    # relink and an extraction. Graph mode runs the same function for each of
    # its libraries, with its own compile and link.
    units = GeneratedUnits(config, cpp_files, ir_files, linked_ir, binary_path,
                           nounwind, byval, thread_locals,
                           files -> compile_to_ir(config, files),
                           ir -> (l = link_optimize_ir(config, ir, output_name);
                                  (l, create_library(config, l; per_tu_ir=ir))))
    metadata_path = run_generated_units!(units, metadata_path)
    binary_path = units.binary_path

    # A `[types] records` entry the DWARF still does not define is named.
    _report_invisible_records(config, metadata_path)
    # ...and a `[types] instantiate` entry the metadata cannot offer a wrapper.
    _report_unbound_instances(config, metadata_path)
    # ...and the members of a `[types] templates` entry that do not compile.
    _report_dropped_members(config, metadata_path)

    # Guard: the functions metadata says are wrappable must actually be reachable
    # through the dynamic symbol table the generated wrapper will dlsym against.
    # BEFORE save_project_hash — a build that fails this must not leave a cache
    # marker claiming it succeeded.
    verify_wrap_surface(config, binary_path, metadata_path)

    # Step 5: Save project hash for future cache hits: the one taken before the
    # build, which is what it compiled. A staged set is recorded as complete
    # first: a marker must not name one nobody would publish.
    staged && OutputSets.built!(config)
    save_project_hash(config; hash=project_hash)

    # Timed HERE, not before step 4. DWARF extraction is part of the build and on
    # a large library it dominates it: llama.cpp linked at 73s and then spent 18
    # further minutes parsing a 252 MB readelf dump, while this line claimed
    # "done: 73.69s". Anyone profiling the pipeline off that number would look in
    # exactly the wrong place.
    elapsed = round(time() - start_time, digits=2)
    println("  done: $(elapsed)s")

    return binary_path
end
