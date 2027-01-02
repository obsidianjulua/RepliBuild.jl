#!/usr/bin/env julia
# Compiler.jl - C++ to LLVM IR compilation and linking
# Full control over LLVM/Clang for Julia interoperability
# Extracts metadata during compilation for automatic wrapper generation

module Compiler

using Dates
using JSON
using Libdl
using LLVM
import SHA

# Import from parent RepliBuild module
import ..ConfigurationManager
import ..ConfigurationManager: RepliBuildConfig, get_source_files, get_include_dirs, get_auto_include_dirs,
                                get_compile_flags, get_build_path, get_output_path,
                                get_library_name, get_module_name, is_parallel_enabled,
                                is_cache_enabled, get_cache_path, with_include_dirs
import ..OutputSets
import ..BuildBridge
import ..Tools
import ..LibDW
import ..LLVMEnvironment
import .._read_json
import .._metadata_int
import ..stl_container_size, .._scope_suffixes, .._outside_template_args, ..INTERNAL_TYPE_BLOCKLIST
import ..host_record_abi
import .._glob_matcher
import .._without_directories
import ..StdStrings
import ..LibraryOpen

export compile_to_ir, link_optimize_ir, create_library, create_executable, compile_project,
       ingest_library,
       extract_compilation_metadata, save_compilation_metadata,
       compute_project_hash, is_project_cache_valid, save_project_hash,
       assemble_bitcode, sanitize_ir_for_julia,
       # Compiler utilities
       needs_recompile, compile_single_to_ir,
       generate_template_instantiations, generate_macro_shims,
       verify_wrap_surface,
       extract_stl_method_symbols, extract_symbols_from_binary,
       extract_mangled_name, extract_dwarf_return_types,
       extract_function_name, extract_class_name,
       dwarf_type_to_julia, get_type_size,
       cpp_to_julia_type, build_type_registry,
       infer_return_type, parse_parameters, parse_function_signatures

# The module's code, by build step. Each file is part of this module; no file
# depends on another at include time, so the order below is the pipeline's.
include("Compiler/Cache.jl")
include("Compiler/CompileIR.jl")
include("Compiler/LinkIR.jl")
include("Compiler/Tier1IR.jl")
include("Compiler/Library.jl")
include("Compiler/Symbols.jl")
include("Compiler/Demangle.jl")
include("Compiler/TypeMap.jl")
include("Compiler/MacroShims.jl")
include("Compiler/UnitTools.jl")
include("Compiler/FirstPassUnits.jl")
include("Compiler/ForcedUnitPlans.jl")
include("Compiler/ForcedUnit.jl")
include("Compiler/TlsUnit.jl")
include("Compiler/GeneratedUnits.jl")
include("Compiler/IRFacts.jl")
include("Compiler/StlMethods.jl")
include("Compiler/DwarfDump.jl")
include("Compiler/ParseDwarfDump.jl")
include("Compiler/DwarfRecords.jl")
include("Compiler/StringLayout.jl")
include("Compiler/Metadata.jl")
include("Compiler/Project.jl")
include("Compiler/Ingest.jl")

end # module Compiler
