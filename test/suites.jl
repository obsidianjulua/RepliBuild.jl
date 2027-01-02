# test/suites.jl — the one list of every test file: which suite owns it, what
# area of the code it covers, and what it needs built first.
#
# Three suites:
#   pkg   `runtests.jl`: what `Pkg.test()` and registration need — the package
#         loads, VERSION has one source, the config surface, the environment
#         doctor, and the structural guards over this list. Seconds, no toolchain.
#   unit  `unit.jl`: every toolchain-free regression test, in one process.
#   dev   `devtests.jl`: everything that compiles, links or JITs, each file in a
#         process of its own, in parallel (`run.jl`).
#
# A file is in exactly one suite (the guard in runtests.jl reads this list, not
# the suites' include lines). `areas` says which parts of `src/` a file
# exercises, so `run.jl --changed` can run what a diff touches:
#
#   :build    the build engine outside `module Compiler`: BuildBridge, LLVMEnvironment,
#             Discovery, DependencyResolver, ConfigurationManager, PackageRegistry,
#             SysConfigGen, VisibilityProbe, ThunkBuilder, the package root
#   :dwarf    DWARF extraction: the parser's files of `module Compiler` (DwarfDump,
#             ParseDwarfDump, DwarfRecords), DWARFParser
#   :c        GeneratorC and the shared generator code (Utils, Generator, DispatchLogic)
#   :cpp      GeneratorCpp, the shared generator code, IRGen, Debug
#   :dialect  src/mlir and IRGen: the JLCS dialect and the IR it is fed
#   :graph    BuildGraph, CMakeGraph, GraphGenerators, GraphRunTree, GraphBuild, GraphMode
#   :rust     the Rust front end: RustBuild, RustABI, RustDWARF, RustGlue
#   :pipeline a whole build, end to end: the fixture jobs
#
# Each file of `module Compiler` (src/Builder/Compiler/) is an area of its own,
# named as the file is: `:ForcedUnit` is ForcedUnit.jl. A change to one selects
# the files that list it and `:pipeline`, not every file that builds something.
# A file lists such an area when
#   - a function of the module that it names can reach code in that file. The
#     pkg suite computes this from the sources and refuses an entry that leaves
#     one out, so these are never a guess. `PARSER` and `PIPELINE` below are
#     the two large cases, by name;
#   - it pins a call site by reading that file's source
#     (`TestSupport.compiler_source`);
#   - it is the live half of a unit file that names functions of that file;
#   - what it builds is there to hold that step (its header says so): the
#     forced unit's live files list the forced unit.
# The older areas stay on every entry, so a path outside the module selects
# what it did. What a narrow selection leaves out, CI's whole dev suite runs.
#
# `areas_of_path` maps a changed path to areas; a file is selected when it
# shares an area with a changed path. A path no rule knows selects everything.
# This file selects everything too, except when only entries of `TESTS` were
# added or edited: those select their own files (`suites_entries_changed`).
#
# `toolchain = true` marks a dev file whose verdict is the toolchain's as much
# as RepliBuild's: it reads what this compiler, DWARF dumper, demangler or
# linker emits for a shape the build relies on, or runs the dialect built
# against this LLVM and MLIR. With the fixture jobs, which run the whole
# pipeline, these are the toolchain set (`run.jl dev --toolchain`): what a
# pull request runs on every cell of CI's matrix, where the whole dev suite
# runs on one cell (.github/workflows/tier2-linux.yml). A red toolchain cell
# beside a green full cell says the toolchain differs; the reverse says the
# change broke something. Keep it small: a file that would pass or fail the
# same way on every LLVM and Julia does not belong in it, and the whole suite
# still runs on every cell after a merge.
#
# `locks` are the fixture directories a file builds in or reads from: two jobs
# sharing a lock never run at the same time. `after` names jobs that must have
# finished (and passed) first: a fixture job (`fixture:<name>`) builds and
# verifies one of the discover-driven fixture projects, and a file that reads
# that fixture's wrapper lists it.

const TEST_DIR = @__DIR__

struct TestFile
    file::String
    suite::Symbol
    areas::Vector{Symbol}
    locks::Vector{String}
    after::Vector{String}
    timeout::Int
    toolchain::Bool
end

T(file, suite, areas; locks = String[], after = String[], timeout = 1800, toolchain = false) =
    TestFile(file, suite, Symbol[areas...], String[locks...], String[after...], timeout, toolchain)

# The discover-driven fixture projects: discover(force) → curated config → build
# → wrap → verify.jl in a child. Each is one job, `fixture:<name>`, that locks
# its own directory. `test/support/fixture.jl <name>` runs one. Each runs the
# whole pipeline, which is the `:pipeline` area: a change to any file of
# `module Compiler` selects them.
struct Fixture
    name::String
    label::String
    areas::Vector{Symbol}
    curated::Dict{String,Any}   # [section][key] = value, seeded after discover
end

const FIXTURES = Fixture[
    Fixture("stress_test", "Stress Test (numerics, vtable, RAII, MLIR)", [:cpp, :dialect, :pipeline], Dict()),
    Fixture("mi_test", "Multiple Inheritance (two-base layout, upcasts)", [:cpp, :dialect, :pipeline], Dict()),
    Fixture("vi_test", "Virtual Inheritance (diamond, dynamic vbase upcasts)", [:cpp, :dialect, :pipeline], Dict()),
    Fixture("stl_test", "STL Templates (vector, string, map)", [:cpp, :dialect, :pipeline],
            Dict("types" => Dict("templates" => ["std::vector<int>", "std::string", "std::map<int, int>",
                                                 "std::vector<stl_test::Pt64>"],
                                 "template_headers" => ["<vector>", "<string>", "<map>", "stl_api.h"]),
                 # Both instantiations of `stl_test::scaled<T>` bound as one
                 # overload set `scaled` (verify.jl, test_function_name_derivation.jl).
                 "wrap" => Dict("rename" => Dict("stl_test_scaled_*" => "scaled")))),
    Fixture("c_test", "C Fundamentals (structs, enums, packed, unions)", [:c, :build, :pipeline], Dict()),
    Fixture("c_abomination_test", "C Edge Cases (opaque structs, nested callbacks)", [:c, :pipeline], Dict()),
    Fixture("callback_test", "Callbacks (Julia ↔ C++)", [:cpp, :dialect, :pipeline], Dict()),
]

# The files of `module Compiler` that are the DWARF parser: `:dwarf` beside their own area.
const COMPILER_DWARF = (:DwarfDump, :ParseDwarfDump, :DwarfRecords)
# What `Compiler.parse_dwarf_dump` can reach: a file that drives the parser lists these.
const PARSER = [:Cache, :Symbols, :Demangle, :TypeMap, :ForcedUnitPlans, :DwarfDump, :ParseDwarfDump,
                :DwarfRecords, :StringLayout, :Metadata]
# What `Compiler.compile_project` can reach: every file of the module but Ingest.jl.
const PIPELINE = [:Cache, :CompileIR, :LinkIR, :Tier1IR, :Library, :Symbols, :Demangle, :TypeMap, :MacroShims,
                  :UnitTools, :FirstPassUnits, :ForcedUnitPlans, :ForcedUnit, :TlsUnit, :GeneratedUnits, :IRFacts,
                  :StlMethods, :DwarfDump, :ParseDwarfDump, :DwarfRecords, :StringLayout, :Metadata, :Project]

const TESTS = TestFile[
    # ── unit: toolchain-free regression tests (runtests.jl's old include list) ──
    T("test_ingest.jl", :unit, [:build, PARSER..., :CompileIR, :UnitTools, :FirstPassUnits, :TlsUnit, :GeneratedUnits, :IRFacts, :StlMethods, :Ingest]),
    T("test_registry.jl", :unit, [:build]),
    T("test_clean.jl", :unit, [:build]),
    T("test_discover_without_llvm.jl", :unit, [:build]),
    T("test_user_messages.jl", :unit, [:build, :Library]),
    T("test_varargs_emission.jl", :unit, [:c]),
    T("test_varargs_any_refused.jl", :unit, [:c, :cpp]),
    T("test_member_offset_names.jl", :unit, [:c, :cpp]),
    T("test_over_aligned_records.jl", :unit, [:c, :cpp, :dialect]),
    T("test_pointee_records.jl", :unit, [:dwarf, :c, :cpp, :TypeMap, :DwarfRecords]),
    T("test_no_layout_storage.jl", :unit, [:c, :cpp, :dialect]),
    T("test_wrapper_text_layout.jl", :unit, [:c, :cpp]),
    T("test_bitflag_enum_params.jl", :unit, [:c]),
    T("test_anon_enum_constants.jl", :unit, [:build, :c, :cpp]),
    T("test_toml_preservation.jl", :unit, [:build]),
    T("test_compile_visibility.jl", :unit, [:build, :Cache, :CompileIR, :Library]),
    T("test_dwarf_version_flag.jl", :unit, [:build, :dwarf, :graph, :Cache, :CompileIR, :Library]),
    T("test_c_generator_policies.jl", :unit, [:c, :MacroShims]),
    T("test_cstring_params.jl", :unit, [:c, :cpp, :TypeMap]),
    T("test_cstring_arg_roots.jl", :unit, [:c, :cpp]),
    T("test_char_bitfield_emission.jl", :unit, [:c, :cpp]),
    T("test_bitfield_members.jl", :unit, [:c, :cpp]),
    T("test_c_sret_classification.jl", :unit, [:c, PARSER..., :IRFacts]),
    T("test_record_natural_layout.jl", :unit, [:c, :cpp]),
    T("test_cpp_mutable_records.jl", :unit, [:cpp]),
    T("test_blob_member_names.jl", :unit, [:c, :cpp]),
    T("test_blob_accessors.jl", :unit, [:c, :cpp]),
    T("test_union_members.jl", :unit, [:c, :cpp]),
    T("test_record_setters.jl", :unit, [:c, :cpp]),
    T("test_cpp_finalizers.jl", :unit, [:cpp, :Symbols, :Demangle, :TypeMap, :Metadata]),
    T("test_factory_field_order.jl", :unit, [:cpp, :Demangle, :TypeMap, :Metadata]),
    T("test_factory_ctor_collisions.jl", :unit, [:cpp, :Demangle, :TypeMap, :Metadata]),
    T("test_structor_variants.jl", :unit, [:dwarf, :cpp, PARSER...]),
    T("test_virtual_dispatch.jl", :unit, [:cpp, :dialect, :Demangle, :TypeMap, :Metadata]),
    T("test_pure_virtual_methods.jl", :unit, [:build, :dwarf, :cpp, :dialect, PARSER...]),
    T("test_delete_base.jl", :unit, [:build, :cpp, :dialect, PARSER..., :FirstPassUnits, :ForcedUnit]),
    T("test_virtual_record_dispatch.jl", :unit, [:build, :cpp, :dialect, PARSER..., :FirstPassUnits, :ForcedUnit]),
    T("test_dwarf_member_sizes.jl", :unit, [:dwarf, PARSER...]),
    T("test_shim_header_guard.jl", :unit, [:build, :c, :Cache, :CompileIR, :MacroShims]),
    T("test_shim_defines.jl", :unit, [:build, :c, :Cache, :CompileIR, :MacroShims]),
    T("test_stl_extract.jl", :unit, [:cpp, :Cache, :Symbols, :FirstPassUnits, :ForcedUnitPlans, :StlMethods, :DwarfDump]),
    T("test_header_enum_provenance.jl", :unit, [:build, :c, :cpp]),
    T("test_c_header_walk.jl", :unit, [:build, :c, :cpp]),
    T("test_dep_cache.jl", :unit, [:build, :MacroShims]),
    T("test_dep_submodules.jl", :unit, [:build]),
    T("test_git_progress.jl", :unit, [:build]),
    T("test_dep_archive.jl", :unit, [:build]),
    T("test_include_shadow.jl", :unit, [:build, :c, :Cache, :CompileIR, :Library]),
    T("test_wrapper_type_bindings.jl", :unit, [:c, :cpp]),
    T("test_struct_layout.jl", :unit, [:dialect, :cpp]),
    T("test_metadata_int.jl", :unit, [:build, :dialect, :c, :cpp]),
    T("test_template_members.jl", :unit, [:dialect, :cpp]),
    T("test_toolchain_records.jl", :unit, [:dwarf, :cpp, :Symbols, :Demangle, :TypeMap, :DwarfRecords, :Metadata]),
    # A standard record holding an empty one (std::variant, a fixed std::span).
    T("test_variant_layout.jl", :unit, [:dwarf, :cpp, PARSER...]),
    T("test_memberless_records.jl", :unit, [:dwarf, :cpp, PARSER...]),
    T("test_coroutine_frames.jl", :unit, [:dwarf, :build, :cpp, PARSER...]),
    T("test_inline_constructors.jl", :unit, [:build, :dwarf, :cpp, PARSER..., :Library, :UnitTools, :FirstPassUnits, :ForcedUnit]),
    T("test_nested_type_aliases.jl", :unit, [:cpp]),
    T("test_inline_methods.jl", :unit, [:build, :dwarf, :cpp, PARSER..., :UnitTools, :FirstPassUnits, :ForcedUnit]),
    T("test_abi_tagged_inline_methods.jl", :unit,
      [:build, :cpp, :Symbols, :Demangle, :FirstPassUnits, :ForcedUnitPlans, :ForcedUnit]),
    T("test_forced_unit_definitions.jl", :unit, [:build, :cpp, :Demangle, :UnitTools, :ForcedUnit]),
    # A member's access where the link kept a call's declaration of it (POCO's RegularExpression::match).
    T("test_call_site_decl.jl", :unit, [:build, :dwarf, :cpp, PARSER..., :FirstPassUnits, :IRFacts]),
    T("test_default_args.jl", :unit, [:build, :cpp, :Symbols, :Demangle, :FirstPassUnits, :ForcedUnitPlans, :ForcedUnit]),
    T("test_default_arg_overloads.jl", :unit,
      [:build, :cpp, :Symbols, :Demangle, :UnitTools, :FirstPassUnits, :ForcedUnitPlans, :ForcedUnit]),
    T("test_visible_records.jl", :unit,
      [:build, :c, :cpp, :Cache, :CompileIR, :UnitTools, :FirstPassUnits, :ForcedUnitPlans, :DwarfDump, :DwarfRecords]),
    T("test_instantiate.jl", :unit, [:build, :cpp, :Symbols, :Demangle, :UnitTools, :FirstPassUnits, :ForcedUnitPlans]),
    T("test_template_members_hidden.jl", :unit,
      [:build, :cpp, :Cache, :Library, :Symbols, :Demangle, :FirstPassUnits, :ForcedUnitPlans]),
    T("test_header_sources.jl", :unit, [:build, :c, :cpp, :Cache, :FirstPassUnits, :ForcedUnitPlans]),
    T("test_std_strings.jl", :unit, [:dwarf, :cpp, :CompileIR, PARSER...]),
    T("test_string_keep.jl", :unit, [:cpp]),
    T("test_ref_returns.jl", :unit, [:cpp]),
    T("test_load_check.jl", :unit, [:build, :cpp, :Library, :Symbols, :StlMethods, :DwarfDump]),
    T("test_record_scope.jl", :unit, [:dwarf, :cpp, PARSER...]),
    T("test_integer_width_overloads.jl", :unit, [:cpp]),
    T("test_tier2_typed_dispatch.jl", :unit, [:cpp]),
    T("test_const_twins.jl", :unit, [:cpp]),
    T("test_const_twin_shapes.jl", :unit, [:cpp]),
    T("test_cpp_return_resolution.jl", :unit, [:cpp]),
    T("test_unheld_float_traps.jl", :unit, [:dialect, :cpp]),
    T("test_iterator_returns.jl", :unit, [:c, :cpp]),
    T("test_typed_pointer_returns.jl", :unit, [:c, :cpp]),
    T("test_type_mapping.jl", :unit, [:dwarf, :c, :cpp, :dialect, PARSER...]),
    T("test_pointer_references.jl", :unit, [:dwarf, :cpp, :TypeMap]),
    T("test_tier2_scalar_widths.jl", :unit, [:cpp]),
    T("test_tier2_pointer_args.jl", :unit, [:cpp, :dialect]),
    T("test_blob_setters.jl", :unit, [:c, :cpp]),
    T("test_export_hygiene.jl", :unit, [:c, :cpp]),
    T("test_cstring_policy.jl", :unit, [:c, :cpp]),
    T("test_introspection.jl", :unit, [:c, :cpp]),
    T("test_enum_underscore_name.jl", :unit, [:c, :cpp]),
    T("test_enum_alias_collision.jl", :unit, [:c, :cpp]),
    T("test_open_enums.jl", :unit, [:c, :cpp]),
    T("test_enumerator_values.jl", :unit, [:c, :cpp]),
    T("test_enumerator_collisions.jl", :unit, [:c, :cpp]),
    T("test_function_name_derivation.jl", :unit, [:c, :cpp, :Demangle, :TypeMap, :Metadata]),
    T("test_underscore_names.jl", :unit, [:c, :cpp]),
    T("test_type_underscores.jl", :unit, [:c, :cpp]),
    T("test_type_renames.jl", :unit, [:build, :c, :cpp]),
    # Closures and other unnamed types, spelled by the file they are in (llama.cpp).
    T("test_closure_names.jl", :unit, [:dwarf, :c, :cpp, PARSER...]),
    # Variables whose own name holds one (concurrencpp).
    T("test_closure_globals.jl", :unit, [:cpp, :Demangle]),
    T("test_typedef_names.jl", :unit, [:c, :cpp, PARSER...]),
    T("test_typedef_values.jl", :unit, [:c, :cpp, PARSER...]),
    T("test_member_twins.jl", :unit, [:c, :cpp]),
    T("test_name_screen.jl", :unit, [:c, :cpp]),
    T("test_type_name_collisions.jl", :unit, [:c, :cpp]),
    T("test_local_entity_names.jl", :unit, [:dwarf, :Demangle, :TypeMap, :ForcedUnitPlans, :Metadata]),
    # A symbol the in-process demangler refuses (clang's `Tn`) goes to llvm-cxxfilt.
    T("test_demangle_fallback.jl", :unit, [:build, :dwarf, :c, :cpp, :Demangle]),
    T("test_symbol_hygiene.jl", :unit, [:build, :cpp, :Symbols, :Demangle, :TypeMap, :Metadata]),
    T("test_config_surface.jl", :unit, [:build]),
    # The flags a wrapped library is opened with (RTLD_DEEPBIND among them).
    T("test_library_open.jl", :unit, [:build, :c, :cpp, :graph, :rust, :Library]),
    T("test_blocking.jl", :unit, [:build, :c, :cpp, :IRFacts, :Metadata]),
    T("test_lengths.jl", :unit, [:build, :c, :cpp]),
    T("test_exclude_symbols.jl", :unit, [:build, :c, :cpp, :Symbols, :Demangle, :FirstPassUnits, :ForcedUnitPlans]),
    T("test_surface_types.jl", :unit, [:c, :cpp]),
    T("test_surface_bases.jl", :unit, [:c, :cpp, :Demangle, :Metadata, :TypeMap]),
    T("test_json_mmap_hygiene.jl", :unit, [:build]),
    T("test_cxx_personality.jl", :unit, [:dialect]),
    T("test_c_bucket_sysroot.jl", :unit, [:build, :CompileIR]),
    T("test_c_bucket_pipe.jl", :unit, [:build]),
    T("test_llp64_widths.jl", :unit, [:dialect, :cpp, :TypeMap]),
    T("test_windows_port.jl", :unit, [:build, :cpp, :Cache, :Library, :Symbols, :DwarfDump]),
    T("test_thunk_manifest.jl", :unit, [:cpp, :Demangle, :TypeMap, :Metadata]),
    T("test_stl_table_matching.jl", :unit, [:build, :cpp, :StlMethods]),
    T("test_jit_runtime_symbols.jl", :unit, [:build, :cpp, :StlMethods]),
    T("test_signal_guard.jl", :unit, [:cpp]),
    T("test_libcxx_exports.jl", :unit, [:build, :cpp, :Library, :FirstPassUnits, :StlMethods]),
    T("test_platform_overlay.jl", :unit, [:build]),
    T("test_portable_paths.jl", :unit, [:build]),
    T("test_codegen_flags.jl", :unit, [:build, :Cache, :CompileIR, :Library]),
    T("test_response_files.jl", :unit, [:build, :CompileIR, :LinkIR, :Library]),
    T("test_tools_resolver.jl", :unit, [:build, :DwarfDump]),
    T("test_hub_sweep_tool.jl", :unit, [:build]),
    T("test_output_sets.jl", :unit, [:build, :c, :cpp, :Cache, :CompileIR, :Library]),
    T("test_cpp_type_matrix_tool.jl", :unit, [:cpp]),
    T("test_bundled_linker.jl", :unit, [:build, :Cache, :CompileIR, :Library]),
    T("test_libdw_reader.jl", :unit, [:dwarf, :DwarfDump, :ParseDwarfDump]),
    T("test_cpp_globals.jl", :unit, [:dwarf, :cpp, PARSER...]),
    # Each instance of a variable template has an accessor of its own.
    T("test_variable_templates.jl", :unit, [:dwarf, :cpp, :c, :Demangle, :TlsUnit]),
    T("test_tls_globals.jl", :unit, [:build, :dwarf, :c, :cpp, :Demangle, :Symbols, :UnitTools, :TlsUnit, :IRFacts]),
    T("test_jlcs_library.jl", :unit, [:build, :dialect]),
    T("test_jlcs_abi_version.jl", :unit, [:build, :dialect]),
    T("test_jlcs_soname.jl", :unit, [:build, :dialect]),
    T("test_thunks_other_dialect.jl", :unit, [:build, :dialect, :Symbols]),
    T("test_deps_build_gate.jl", :unit, [:build, :dialect]),
    T("test_ownership_unit.jl", :unit,
      [:build, :cpp, :dialect, :Library, :Symbols, :UnitTools, :FirstPassUnits, :ForcedUnitPlans, :GeneratedUnits,
       :DwarfRecords, :Project],
      ),
    T("test_cxx_objects.jl", :unit, [:cpp, :dialect]),
    T("test_smart_upcast.jl", :unit, [:build, :cpp, :dialect]),
    T("test_template_dtor_thunks.jl", :unit, [:build, :cpp, :dialect, :StlMethods]),
    T("test_std_function.jl", :unit, [:build, :cpp, :dialect]),
    T("test_std_function_calls.jl", :unit, [:cpp, :dialect]),
    T("test_exception_objects.jl", :unit, [:build, :cpp, :dialect]),
    T("test_virtual_overrides.jl", :unit, [:build, :cpp, :dialect]),
    T("test_override_text.jl", :unit, [:build, :cpp, :dialect, :Demangle, :FirstPassUnits, :ForcedUnit, :ForcedUnitPlans]),
    T("test_string_members.jl", :unit, [:cpp]),
    T("test_text_views.jl", :unit, [:cpp]),
    T("test_own_view.jl", :unit, [:cpp]),
    T("test_streams.jl", :unit, [:cpp]),
    T("test_text_positions.jl", :unit, [:build, :cpp, :Demangle]),
    T("test_vectors.jl", :unit, [:build, :cpp, :Demangle]),
    T("test_stdarray.jl", :unit, [:build, :cpp, :Demangle]),
    T("test_array_of_class.jl", :unit, [:build, :cpp]),
    T("test_element_views.jl", :unit, [:build, :cpp, :Demangle]),
    T("test_init_list.jl", :unit, [:build, :cpp, :Demangle]),
    T("test_containers.jl", :unit, [:build, :cpp, :Demangle]),
    T("test_value_elements.jl", :unit, [:build, :cpp, :Demangle]),
    T("test_members.jl", :unit, [:build, :cpp, :Demangle, :DwarfRecords]),
    T("test_held_elements.jl", :unit, [:build, :cpp, :Demangle]),
    T("test_pointed_containers.jl", :unit, [:build, :cpp, :Demangle]),
    T("test_uncopyable.jl", :unit, [:build, :cpp, :Demangle, :ForcedUnit]),
    T("test_complex_members.jl", :unit, [:build, :cpp, :Demangle]),
    T("test_tuples.jl", :unit, [:build, :cpp, :Demangle]),
    T("test_member_static.jl", :unit, [:cpp]),
    T("test_member_receivers.jl", :unit, [:cpp]),
    T("test_derived_refs.jl", :unit, [:cpp]),
    T("test_taken_refs.jl", :unit, [:build, :cpp, :Demangle]),
    T("test_foreign_objects.jl", :unit, [:cpp, :dialect]),
    T("test_overload_dispatch.jl", :unit, [:cpp]),
    T("test_real_params.jl", :unit, [:cpp]),
    T("test_integer_params.jl", :unit, [:cpp]),
    T("test_string_beside_char_pointer.jl", :unit, [:cpp]),
    T("test_view_overloads.jl", :unit, [:cpp]),
    T("test_base_same_name.jl", :unit, [:cpp]),
    T("test_argument_names.jl", :unit, [:c, :cpp]),
    T("test_identifier_names.jl", :unit, [:c, :cpp]),
    T("test_enum_legacy_names.jl", :unit, [:c]),
    T("test_padding_class.jl", :unit, [:c]),
    T("test_struct_values.jl", :unit, [:c, :cpp]),
    T("test_wide_readers.jl", :unit, [:c, :cpp]),
    T("test_scalar_constructors.jl", :unit, [:c, :cpp]),
    T("test_cpp_varargs_byvalue.jl", :unit, [:cpp, :Demangle, :TypeMap, :Metadata]),
    T("test_cpp_padding_class.jl", :unit, [:cpp, :Demangle, :TypeMap, :Metadata]),
    T("test_llvm_tool_table.jl", :unit, [:build]),
    T("test_llvm_prefix_search.jl", :unit, [:build]),
    T("test_doctor_llvm_probe.jl", :unit, [:build]),
    T("test_host_support.jl", :unit, [:build]),
    T("test_load_order.jl", :unit, [:build]),
    T("test_precompile_workload.jl", :unit, [:build, :dialect, :cpp]),
    T("test_llvm_env_isolation.jl", :unit, [:build]),
    T("test_toolchain_advice.jl", :unit, [:build]),
    T("test_project_hash.jl", :unit, [:build, PIPELINE...]),
    T("test_compile_never_ran.jl", :unit, [:build, :Cache, :CompileIR, :Library, :FirstPassUnits, :ForcedUnitPlans]),
    T("test_toolchain_switch.jl", :unit, [:build, :c, :Cache, :CompileIR, :Library]),
    T("test_noexcept_routing.jl", :unit, [:cpp, :IRFacts, :Metadata, :Project]),
    T("test_c_linkage_unwind.jl", :unit, [:build, :c, :cpp, :IRFacts, :Metadata]),
    T("test_alias_signatures.jl", :unit, [:build, :c, :cpp, :Metadata]),
    T("test_static_shares_export.jl", :unit, [:dwarf, PARSER..., :IRFacts]),
    T("test_by_value_crossing.jl", :unit, [:dialect, :cpp, PARSER...]),
    T("test_template_arg_records.jl", :unit, [:build, :dialect, :cpp, :DwarfRecords]),
    T("test_placeholder_references.jl", :unit, [:cpp]),
    T("test_byvalue_class_temporaries.jl", :unit, [:dialect, :cpp, :Demangle]),
    T("test_packed_layout.jl", :unit, [:dialect, :cpp, PARSER...]),
    T("test_thunk_byte_regions.jl", :unit, [:dialect, :cpp]),
    T("test_const_members.jl", :unit, [:cpp, :dialect]),
    T("test_sysv_record_abi.jl", :unit, [:dialect, :cpp]),
    T("test_record_index.jl", :unit, [:dialect, :c, :cpp]),
    T("test_aapcs64_record_abi.jl", :unit, [:dialect, :c, :cpp]),
    T("test_simd_vectors.jl", :unit, [:dwarf, :c, :cpp, PARSER...]),
    T("test_emission_determinism.jl", :unit, [:dwarf, :c, :cpp, PARSER..., :FirstPassUnits]),
    T("test_callback_docs.jl", :unit, [:c, :cpp, :Demangle, :TypeMap, :Metadata]),
    T("test_function_pointer_types.jl", :unit, [:c, :cpp, :Demangle, :TypeMap, :Metadata]),
    T("test_conflicted_names.jl", :unit, [:dwarf, :c, :cpp, PARSER...]),
    T("test_scoped_names.jl", :unit, [:dwarf, :cpp, PARSER...]),
    T("test_build_graph.jl", :unit, [:graph]),
    T("test_cmake_graph.jl", :unit, [:graph]),
    T("test_graph_build.jl", :unit, [:graph, :Library]),
    T("test_graph_generators.jl", :unit, [:graph]),
    T("test_graph_run_tree.jl", :unit, [:graph]),
    T("test_graph_project_targets.jl", :unit, [:graph]),
    T("test_graph_mode.jl", :unit, [:graph, :cpp, :dwarf, :Cache, :DwarfDump, :ParseDwarfDump, :Symbols]),
    T("test_graph_units.jl", :unit, [:graph, :build, :Cache, :Demangle, :GeneratedUnits, :ForcedUnitPlans]),
    T("test_graph_types.jl", :unit, [:graph, :build, :cpp, :Cache, :FirstPassUnits]),
    T("test_forced_unit_reach.jl", :unit, [:build, :cpp, :Symbols, :Demangle, :UnitTools, :ForcedUnit]),
    T("test_heap_objects.jl", :unit, [:build, :cpp, :Symbols, :Demangle, :FirstPassUnits, :ForcedUnitPlans, :ForcedUnit]),
    # A class with no constructor in its source, and a virtual call on a zeroed record (concurrencpp's async_lock).
    T("test_implicit_ctor.jl", :unit, [:build, :cpp, :Symbols, :Demangle, :FirstPassUnits, :ForcedUnitPlans, :ForcedUnit]),
    T("test_header_order.jl", :unit, [:build, :cpp, :UnitTools]),
    # The closures a generated unit runs in threads share no variable with it (GLM lost types at random).
    T("test_threaded_closures.jl", :unit, [:build, :cpp, :ForcedUnit, :UnitTools]),
    # The Rust front end, on vendored dumps and IR (test/fixtures/rust).
    T("test_rust_abi.jl", :unit, [:rust, :build]),
    T("test_rust_dwarf.jl", :unit, [:rust]),
    T("test_rust_config.jl", :unit, [:rust, :build]),
    T("test_rust_thunks.jl", :unit, [:rust, :Library]),
    T("test_rust_wrap.jl", :unit, [:rust]),
    T("test_rust_glue.jl", :unit, [:rust, :build]),
    T("test_rust_discover.jl", :unit, [:rust, :build]),
    T("test_doctor_rust.jl", :unit, [:rust, :build]),
    T("test_cross_library_types.jl", :unit,
      [:graph, :c, :cpp, :Cache, :Demangle, :TypeMap, :ForcedUnitPlans, :DwarfDump, :DwarfRecords, :Metadata]),

    # ── dev: compiles, links or JITs ─────────────────────────────────────────
    # The pipeline end to end on stress_test, and ingest on c_test's library.
    T("test_pipeline_live.jl", :dev, [:build, :pipeline, :Project],
      locks = ["stress_test"], after = ["fixture:stress_test"], toolchain = true),
    T("test_jit_runtime_symbols_live.jl", :dev, [:build, :cpp, :Symbols, :StlMethods, :DwarfDump],
      locks = ["stl_test"], after = ["fixture:stl_test"], toolchain = true),
    T("test_signal_guard_live.jl", :dev, [:cpp], locks = ["signal_guard_test"], toolchain = true),
    T("test_ingest_live.jl", :dev, [:build, :c, :Ingest], locks = ["c_test"], after = ["fixture:c_test"]),
    T("test_registry_local_first.jl", :dev, [:build], locks = ["c_test"], after = ["fixture:c_test"]),
    # The dialect: templates, exceptions, unwinding, AOT, invariants, producers, ABI.
    T("test_mlir_templates.jl", :dev, [:dialect], toolchain = true),
    T(joinpath("callback_test", "test_exceptions.jl"), :dev, [:cpp, :dialect],
      locks = ["callback_test"], after = ["fixture:callback_test"], toolchain = true),
    T("test_jit_unwind.jl", :dev, [:dialect], toolchain = true),
    T("test_aot_thunks.jl", :dev, [:cpp, :dialect, :Symbols, :DwarfDump], locks = ["aot_test"], toolchain = true),
    T("test_jlcs_invariants.jl", :dev, [:dialect], toolchain = true),
    T("test_jlcs_artifact_live.jl", :dev, [:dialect], toolchain = true),
    T("test_jlcs_abi_live.jl", :dev, [:dialect], toolchain = true),
    T("test_jlcs_soname_live.jl", :dev, [:dialect], toolchain = true),
    T("test_thunks_other_dialect_live.jl", :dev, [:build, :cpp, :dialect, :Symbols]),
    T("test_ownership_unit_live.jl", :dev,
      [:build, :cpp, :Library, :Symbols, :UnitTools, :ForcedUnitPlans, :GeneratedUnits, :DwarfDump, :DwarfRecords, :Project],
      locks = ["ownership_test"]),
    T("test_cxx_objects_live.jl", :dev, [:cpp, :dialect], locks = ["ownership_test"]),
    T("test_smart_pointee_live.jl", :dev, [:build, :cpp, :dialect, :GeneratedUnits], locks = ["smart_pointee_test"]),
    T("test_smart_upcast_live.jl", :dev, [:build, :cpp, :dialect, :GeneratedUnits], locks = ["smart_upcast_test"]),
    T("test_template_dtor_thunks_live.jl", :dev, [:build, :cpp, :dialect, :FirstPassUnits, :StlMethods],
      locks = ["template_dtor_test"]),
    T("test_template_instance_ownership_live.jl", :dev, [:build, :cpp, :FirstPassUnits, :GeneratedUnits],
      locks = ["template_owned_test"]),
    # A class's virtual functions implemented in Julia, called by the library.
    T("test_virtual_overrides_live.jl", :dev,
      [:build, :cpp, :dialect, :Symbols, :Demangle, :UnitTools, :ForcedUnitPlans, :GeneratedUnits, :DwarfRecords, :Metadata],
      locks = ["virtual_override_test"], toolchain = true),
    T("test_override_text_live.jl", :dev, [:build, :cpp, :dialect, :GeneratedUnits, :ForcedUnit], locks = ["override_text_test"]),
    T("test_override_headers_live.jl", :dev, [:build, :cpp, :UnitTools, :GeneratedUnits, :ForcedUnitPlans],
      locks = ["override_header_test"]),
    T("test_std_function_live.jl", :dev,
      [:build, :cpp, :dialect, :Symbols, :Demangle, :ForcedUnitPlans, :GeneratedUnits, :DwarfDump],
      locks = ["std_function_test"], toolchain = true),
    T("test_exception_objects_live.jl", :dev, [:build, :cpp, :dialect, :Symbols, :GeneratedUnits, :DwarfDump], toolchain = true),
    T("test_string_members_live.jl", :dev, [:build, :cpp, PARSER...], locks = ["string_members_test"]),
    T("test_text_views_live.jl", :dev, [:build, :cpp, :GeneratedUnits], locks = ["text_views_test"]),
    T("test_text_views_back_live.jl", :dev, [:build, :cpp, :GeneratedUnits], locks = ["text_views_back_test"]),
    T("test_own_view_live.jl", :dev, [:build, :cpp, :GeneratedUnits], locks = ["own_view_test"]),
    T("test_text_positions_live.jl", :dev, [:build, :cpp, :Demangle, :GeneratedUnits], locks = ["text_positions_test"]),
    T("test_streams_live.jl", :dev, [:build, :cpp, :GeneratedUnits], locks = ["streams_test"]),
    T("test_vectors_live.jl", :dev, [:build, :cpp, :Demangle, :GeneratedUnits], locks = ["vectors_test"]),
    T("test_stdarray_live.jl", :dev, [:build, :cpp, :Demangle, :GeneratedUnits], locks = ["stdarray_test"]),
    T("test_array_of_class_live.jl", :dev, [:build, :cpp, :GeneratedUnits], locks = ["array_of_class_test"]),
    T("test_element_views_live.jl", :dev, [:build, :cpp, :Demangle, :GeneratedUnits], locks = ["element_views_test"]),
    T("test_init_list_live.jl", :dev, [:build, :cpp, :Demangle, :GeneratedUnits], locks = ["init_list_test"]),
    T("test_containers_live.jl", :dev, [:build, :cpp, :Demangle, :GeneratedUnits], locks = ["containers_test"]),
    T("test_value_elements_live.jl", :dev, [:build, :cpp, :Demangle, :GeneratedUnits], locks = ["value_elements_test"]),
    T("test_members_live.jl", :dev, [:build, :cpp, PARSER...], locks = ["members_test"]),
    T("test_held_elements_live.jl", :dev, [:build, :cpp, PARSER...], locks = ["held_elements_test"]),
    T("test_pointed_containers_live.jl", :dev, [:build, :cpp, :dialect, :Demangle, :GeneratedUnits], locks = ["pointed_containers_test"]),
    T("test_uncopyable_live.jl", :dev, [:build, :cpp, :Demangle, :GeneratedUnits, :ForcedUnit], locks = ["uncopyable_test"], toolchain = true),
    T("test_complex_members_live.jl", :dev, [:build, :cpp, :Demangle, :GeneratedUnits], locks = ["complex_members_test"]),
    T("test_tuples_live.jl", :dev, [:build, :cpp, :Demangle, :GeneratedUnits], locks = ["tuples_test"]),
    T("test_const_twins_live.jl", :dev, [:build, :cpp], locks = ["const_twin_test"]),
    T("test_member_static_live.jl", :dev, [:build, :cpp], locks = ["member_static_test"]),
    T("test_member_receivers_live.jl", :dev, [:build, :cpp], locks = ["member_receivers_test"]),
    T("test_derived_refs_live.jl", :dev, [:build, :cpp], locks = ["derived_refs_test"]),
    # A held smart pointer at `T&`, and a string stream at its own class.
    T("test_taken_refs_live.jl", :dev, [:build, :cpp, :dialect, :GeneratedUnits], locks = ["taken_refs_test"]),
    T("test_foreign_objects_live.jl", :dev, [:cpp, :dialect], locks = ["foreign_ref_test"]),
    T("test_overload_dispatch_live.jl", :dev, [:build, :cpp], locks = ["overload_dispatch_test"]),
    # Overloads that take a view of characters at one position (toml++'s parse).
    T("test_view_overloads_live.jl", :dev, [:build, :cpp, :GeneratedUnits], locks = ["view_overloads_test"]),
    T("test_real_params_live.jl", :dev, [:build, :cpp], locks = ["real_params_test"]),
    T("test_integer_params_live.jl", :dev, [:build, :cpp], locks = ["integer_params_test"]),
    # Overloads told apart by what their containers hold (tinygltf::Value's shape).
    T("test_container_overloads_live.jl", :dev, [:build, :cpp], locks = ["container_overloads_test"]),
    T("test_underscore_names_live.jl", :dev, [:build, :cpp], locks = ["underscore_names_test"]),
    T("test_type_renames_live.jl", :dev, [:build, :c, :cpp], locks = ["type_rename_test"]),
    T("test_type_underscores_live.jl", :dev, [:build, :c, :cpp], locks = ["type_underscore_test"]),
    T("test_closure_names_live.jl", :dev, [:build, :dwarf, :cpp, :ParseDwarfDump], locks = ["closure_name_test"]),
    T("test_closure_globals_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["closure_global_test"]),
    T("test_typedef_names_live.jl", :dev, [:build, :c, :cpp], locks = ["typedef_name_test"]),
    T("test_typedef_values_live.jl", :dev, [:build, :c, :cpp], locks = ["typedef_value_test"]),
    T("test_member_twins_live.jl", :dev, [:build, :c, :cpp], locks = ["member_twins_test"]),
    T("test_surface_bases_live.jl", :dev, [:build, :cpp], locks = ["surface_bases_test"]),
    T("test_base_same_name_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["base_same_name_test"]),
    T("test_scoped_names_live.jl", :dev, [:dwarf, :cpp, :ParseDwarfDump, :DwarfRecords],
      locks = ["scoped_names_test"], toolchain = true),
    T("test_void_typedef_live.jl", :dev, [:dwarf, :cpp], locks = ["void_typedef_test"]),
    T("test_win64_abi.jl", :dev, [:dialect], toolchain = true),
    T("test_jlcs_producers.jl", :dev, [:dialect], toolchain = true),
    T("test_struct_abi.jl", :dev, [:dialect, :cpp], toolchain = true),
    T("test_sysv_abi_oracle.jl", :dev, [:dialect], toolchain = true),
    T("test_aapcs64_abi_spec.jl", :dev, [:dialect], toolchain = true),
    T("test_sysv_live.jl", :dev, [:dialect, :cpp], locks = ["sysv_live_test"], toolchain = true),
    T("test_register_slot_live.jl", :dev, [:dialect, :cpp], toolchain = true),
    T("test_simd_vectors_live.jl", :dev, [:dwarf, :c, :cpp, :ParseDwarfDump], locks = ["simd_live_test"], toolchain = true),
    T("test_vector_return_names_live.jl", :dev, [:dwarf, :cpp, :Demangle], locks = ["vector_return_test"], toolchain = true),
    T("test_multilib_jit.jl", :dev, [:cpp],
      locks = ["mi_test", "vi_test"], after = ["fixture:mi_test", "fixture:vi_test"], toolchain = true),
    T("test_debug_inspection.jl", :dev, [:cpp], locks = ["mi_test", "vi_test"], after = ["fixture:mi_test", "fixture:vi_test"]),
    # The build engine, live.
    T("test_wrap_surface_guard.jl", :dev, [:build, :CompileIR, :Tier1IR, :Symbols, :ForcedUnitPlans, :DwarfDump], toolchain = true),
    T("test_visibility_probe.jl", :dev, [:build]),
    T("test_c_inprocess.jl", :dev, [:build, :c, :LinkIR, :Tier1IR],
      locks = ["c_test"], after = ["fixture:c_test"], toolchain = true),
    T("test_shim_defines_live.jl", :dev, [:build, :c, :MacroShims], locks = ["shim_defines_test"]),
    T("test_cache_invalidation.jl", :dev, [:build, :Cache, :CompileIR]),
    T("test_build_markers_live.jl", :dev, [:build, :Cache, :CompileIR, :Library, :Project]),
    T("test_hub_sweep_live.jl", :dev, [:build, :c]),
    T("test_rebuild_keeps_live.jl", :dev, [:build, :cpp, :Cache, :Project]),
    T("test_reproducible_link.jl", :dev, [:build, :CompileIR, :LinkIR, :Library], toolchain = true),
    T("test_bundled_linker_live.jl", :dev, [:build, :c, :Cache, :CompileIR, :Library], toolchain = true),
    T("test_libdw_dwarf_live.jl", :dev, [:dwarf, PARSER...], locks = ["libdw_test"], toolchain = true),
    T("test_bundled_dwarfdump_live.jl", :dev, [:dwarf, :cpp], toolchain = true),
    T("test_dwarf_attribution.jl", :dev, [:dwarf, PARSER...], toolchain = true),
    T("test_sysconfiggen.jl", :dev, [:build]),
    T("test_link_cmdline_limit.jl", :dev, [:build, :LinkIR, :Library], toolchain = true),
    # By-value records, live, on both tiers.
    T("test_abi_nested.jl", :dev, [:c], locks = ["abi_nested_test"]),
    T("test_c_sret_abi.jl", :dev, [:c, :IRFacts], locks = ["c_sret_test"]),
    T("test_cpp_record_routing.jl", :dev, [:cpp], locks = ["cpp_routing_test"]),
    T("test_memberless_live.jl", :dev, [:dwarf, :cpp, :ParseDwarfDump, :DwarfRecords, :Metadata],
      locks = ["memberless_test"], toolchain = true),
    T("test_coroutine_frames_live.jl", :dev, [:build, :dwarf, :cpp, :ParseDwarfDump, :DwarfRecords],
      locks = ["coroutine_frame_test"], toolchain = true),
    T("test_declared_enum_members_live.jl", :dev, [:dwarf, :dialect, :cpp, :ParseDwarfDump], locks = ["declared_enum_test"]),
    T("test_inline_ctors_live.jl", :dev,
      [:build, :dwarf, :cpp, :Library, :Demangle, :UnitTools, :FirstPassUnits, :ForcedUnitPlans, :ForcedUnit,
       :GeneratedUnits, :ParseDwarfDump],
      locks = ["inline_ctor_test"], toolchain = true),
    # Header constructors declared always_inline (reactphysics3d's RP3D_FORCE_INLINE).
    T("test_always_inline_ctors_live.jl", :dev, [:build, :dwarf, :cpp, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits],
      locks = ["always_inline_test"]),
    T("test_simd_union_live.jl", :dev, [:dialect, :cpp], locks = ["simd_union_test"]),
    T("test_narrow_args_live.jl", :dev, [:dialect, :cpp], locks = ["narrow_arg_test"]),
    T("test_char_bitfield_live.jl", :dev, [:c, :cpp, :dialect], locks = ["char_bitfield_c_test", "char_bitfield_cpp_test"]),
    T("test_bitfield_members_live.jl", :dev, [:c, :cpp, :dialect], locks = ["bitfield_members_c_test", "bitfield_members_cpp_test"]),
    T("test_tier2_pointer_args_live.jl", :dev, [:cpp, :dialect], locks = ["pointer_arg_test"]),
    T("test_pointer_references_live.jl", :dev, [:dwarf, :cpp, :dialect, :TypeMap], locks = ["pointer_ref_test"]),
    T("test_name_screen_live.jl", :dev, [:c, :cpp, :dialect], locks = ["name_screen_test"]),
    T("test_type_name_collisions_live.jl", :dev, [:build, :c], locks = ["type_name_collision_test"]),
    T("test_field_ctor_shadow_live.jl", :dev, [:build, :c, :cpp], locks = ["field_ctor_shadow_test"]),
    T("test_member_offset_names_live.jl", :dev, [:build, :c, :cpp], locks = ["member_names_test"]),
    T("test_callback_docs_live.jl", :dev, [:build, :c, :cpp], locks = ["callback_docs_test"]),
    T("test_vptr_blob_live.jl", :dev, [:build, :c, :cpp], locks = ["vptr_blob_test"]),
    T("test_blob_accessors_live.jl", :dev, [:build, :c, :cpp], locks = ["blob_accessors_test"]),
    T("test_union_members_live.jl", :dev, [:build, :c, :cpp], locks = ["union_members_test"]),
    T("test_record_setters_live.jl", :dev, [:build, :c, :cpp], locks = ["record_setters_test"]),
    T("test_over_aligned_records_live.jl", :dev, [:build, :c, :cpp, :dialect], locks = ["over_aligned_test"]),
    T("test_pointee_records_live.jl", :dev, [:build, :dwarf, :c, :cpp, :ParseDwarfDump, :DwarfRecords, :Metadata],
      locks = ["system_struct_test"]),
    T("test_no_layout_storage_live.jl", :dev, [:build, :c, :cpp, :dialect], locks = ["no_layout_storage_test"]),
    T("test_header_enums_live.jl", :dev, [:build, :c, :cpp], locks = ["header_enums_test"]),
    T("test_c_header_walk_live.jl", :dev, [:build, :c], locks = ["c_header_walk_test"]),
    T("test_argument_names_live.jl", :dev, [:build, :c, :cpp], locks = ["argument_names_test"]),
    T("test_identifier_names_live.jl", :dev, [:build, :dwarf, :c, :cpp], locks = ["identifier_names_test"]),
    T("test_padding_class_live.jl", :dev, [:build, :c, :cpp, :dialect], locks = ["padding_class_test"]),
    T("test_struct_values_live.jl", :dev, [:build, :c, :cpp], locks = ["struct_values_test"]),
    T("test_wide_readers_live.jl", :dev, [:build, :c, :cpp], locks = ["wide_readers_test"]),
    T("test_scalar_constructors_live.jl", :dev, [:build, :c, :cpp], locks = ["scalar_constructor_test"]),
    T("test_cpp_varargs_byvalue_live.jl", :dev, [:build, :cpp, :dialect, :Metadata], locks = ["padding_class_test"]),
    T("test_cpp_padding_class_live.jl", :dev, [:build, :cpp, :dialect, :Metadata], locks = ["padding_class_test"]),
    T("test_wide_enums_live.jl", :dev, [:dwarf, :cpp], locks = ["wide_enum_test"]),
    T("test_type_mapping_live.jl", :dev, [:dwarf, :c, :cpp, :dialect, :TypeMap, :ParseDwarfDump, :DwarfRecords],
      locks = ["typemap_c_test", "typemap_cpp_test"]),
    T("test_nested_type_aliases_live.jl", :dev, [:dwarf, :cpp], locks = ["nested_type_test"]),
    T("test_cpp_globals_live.jl", :dev, [:dwarf, :cpp, PARSER...], locks = ["cpp_globals_test"], toolchain = true),
    # Each instance of a variable template, read and written through its own accessor.
    T("test_variable_templates_live.jl", :dev, [:dwarf, :cpp, :Demangle, :TlsUnit, :DwarfRecords],
      locks = ["variable_template_test"], toolchain = true),
    # Thread-local globals, read from a second thread.
    T("test_tls_globals_live.jl", :dev, [:build, :dwarf, :c, :cpp, :Symbols, :TlsUnit, :GeneratedUnits, :IRFacts],
      locks = ["tls_global_test"], toolchain = true),
    T("test_inline_methods_live.jl", :dev,
      [:build, :dwarf, :cpp, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits, :ParseDwarfDump, :DwarfRecords],
      locks = ["inline_method_test"]),
    # [wrap] exclude_symbols naming members only the forced unit defines (tomlplusplus's path::begin*).
    T("test_exclude_inline_live.jl", :dev,
      [:build, :dwarf, :cpp, :Symbols, :Demangle, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits],
      locks = ["exclude_inline_test"]),
    # A class template specialised on an enumerator, a `short`, a `bool`, an `unsigned` (Boost.Multiprecision's number<>).
    T("test_enum_template_args_live.jl", :dev,
      [:build, :dwarf, :cpp, :CompileIR, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits],
      locks = ["enum_template_arg_test"]),
    T("test_abi_tagged_inline_methods_live.jl", :dev,
      [:build, :dwarf, :cpp, :Demangle, :UnitTools, :FirstPassUnits, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits],
      locks = ["abi_tag_inline_test"], toolchain = true),
    # Inline members defined in another header than their class's (yaml-cpp's node/impl.h, "-inl.h").
    T("test_inline_other_header_live.jl", :dev, [:build, :dwarf, :cpp, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits],
      locks = ["inline_other_header_test"], toolchain = true),
    # A header that defines functions (fmt's format-inl.h, clipper2's clipper.export.h) and the forced unit.
    T("test_defining_headers_live.jl", :dev, [:build, :cpp, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits],
      locks = ["defining_header_test"]),
    # One that compiles only after another header (spdlog's thread_pool-inl.h), in both units.
    T("test_inl_header_live.jl", :dev, [:build, :cpp, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits],
      locks = ["inl_header_test"]),
    # A `new`, default-argument or delete row whose error names no line of the unit (spdlog's circular_q<async_msg>).
    T("test_heap_row_alone_live.jl", :dev, [:build, :cpp, :UnitTools, :ForcedUnit, :GeneratedUnits],
      locks = ["heap_row_alone_test"]),
    T("test_implicit_ctor_live.jl", :dev, [:build, :cpp, :dialect, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits],
      locks = ["implicit_ctor_test"]),
    # A header that compiles only after another one (concurrencpp's errors.h), in both units.
    T("test_header_order_live.jl", :dev, [:build, :cpp, :dialect, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits],
      locks = ["header_order_test"]),
    T("test_fragment_header_live.jl", :dev, [:build, :cpp, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits],
      locks = ["fragment_header_test"]),
    T("test_default_args_live.jl", :dev, [:build, :dwarf, :cpp, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits],
      locks = ["default_arg_test"], toolchain = true),
    # A public member whose only linked declaration was made for a call (POCO's RegularExpression::match).
    T("test_call_site_decl_live.jl", :dev,
      [:build, :dwarf, :cpp, PARSER..., :IRFacts, :ForcedUnit, :GeneratedUnits, :Project],
      locks = ["call_site_decl_test"], toolchain = true),
    # A shorter call that compiles only as another overload (Imath's half, tinygltf's Value).
    T("test_default_arg_overloads_live.jl", :dev,
      [:build, :dwarf, :cpp, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits],
      locks = ["default_overload_test"]),
    T("test_visible_records_live.jl", :dev, [:build, :dwarf, :cpp, :FirstPassUnits, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits],
      locks = ["visible_record_test"]),
    # A C library's: the same key through the C bucket's compiler.
    T("test_c_records_live.jl", :dev, [:build, :dwarf, :c, :FirstPassUnits, :DwarfDump, :DwarfRecords, :ParseDwarfDump, :Metadata],
      locks = ["c_records_test"]),
    T("test_instantiate_live.jl", :dev, [:build, :dwarf, :cpp, :Library, :Symbols, :FirstPassUnits, :ForcedUnitPlans, :DwarfDump],
      locks = ["instantiate_test"]),
    # A [types] templates entry's members under -fvisibility=hidden, and an instance only that unit names.
    T("test_template_members_hidden_live.jl", :dev,
      [:build, :dwarf, :cpp, :Cache, :Library, :Symbols, :FirstPassUnits, :ForcedUnitPlans, :StlMethods, :DwarfDump],
      locks = ["template_hidden_test"], toolchain = true),
    T("test_tn_names_live.jl", :dev, [:build, :dwarf, :cpp, :Demangle], locks = ["tn_template_test"], toolchain = true),
    # A plain overload beside a function template, in the forced unit and in [types] instantiate.
    T("test_overload_template_live.jl", :dev,
      [:build, :dwarf, :cpp, :UnitTools, :FirstPassUnits, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits],
      locks = ["overload_template_test"]),
    # Members declared `&`/`&&`, constructor templates' instances and friends defined in their class.
    T("test_member_gaps_live.jl", :dev,
      [:build, :dwarf, :cpp, :Symbols, :Demangle, :UnitTools, :FirstPassUnits, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits,
       :DwarfDump, :Metadata],
      locks = ["member_gaps_test"], toolchain = true),
    # A [types] templates entry with a member that is an error for its arguments (Eigen's Matrix, simdjson_result).
    T("test_partial_templates_live.jl", :dev,
      [:build, :dwarf, :cpp, :CompileIR, :Symbols, :UnitTools, :FirstPassUnits, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits,
       :DwarfDump, :Metadata, :Project],
      locks = ["partial_template_test"], toolchain = true),
    # A class an amalgamated source declares and a shipped header repeats (simdjson.cpp).
    T("test_source_declared_live.jl", :dev,
      [:build, :dwarf, :cpp, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits, :Metadata],
      locks = ["amalgam_test"]),
    # A dependency whose src/ has a features.h and a time.h of its own.
    T("test_include_shadow_live.jl", :dev, [:build, :c, :cpp, :Cache, :CompileIR], locks = ["include_shadow_test"]),
    T("test_header_sources_live.jl", :dev, [:build, :c, :cpp, :Symbols, :FirstPassUnits, :ForcedUnitPlans, :DwarfDump],
      locks = ["header_sources_test"]),
    T("test_sret_in_caller_buffer.jl", :dev, [:dialect, :cpp, PARSER...], locks = ["sret_inplace_test"], toolchain = true),
    T("test_string_keep_live.jl", :dev, [:build, :dialect, :cpp, :StringLayout], locks = ["string_keep_test"]),
    T("test_ref_returns_live.jl", :dev, [:build, :dialect, :cpp, :GeneratedUnits, :StringLayout], locks = ["ref_return_test"]),
    T("test_single_load_live.jl", :dev, [:build, :cpp, :Library, :Symbols], locks = ["single_load_test"]),
    T("test_template_arg_records_live.jl", :dev, [:build, :dialect, :cpp, :DwarfRecords], locks = ["tmplarg_records_test"]),
    T("test_const_tmplarg_records_live.jl", :dev, [:build, :dialect, :cpp], locks = ["const_tmplarg_test"]),
    T("test_tmplarg_array_live.jl", :dev, [:build, :dialect, :cpp], locks = ["tmplarg_array_test"]),
    T("test_iterator_returns_live.jl", :dev, [:dwarf, :cpp, :dialect], locks = ["iterator_return_test"]),
    T("test_placeholder_references_live.jl", :dev, [:dialect, :cpp], locks = ["placeholder_refs_test"]),
    T("test_byvalue_class_live.jl", :dev, [:dialect, :cpp, :Symbols, :DwarfDump], locks = ["byvalue_class_test"]),
    T("test_unemitted_copy_live.jl", :dev, [:build, :dialect, :cpp, :Symbols, :GeneratedUnits, :DwarfDump],
      locks = ["made_temp_test"]),
    T("test_determinism_fixture.jl", :dev, [:dwarf, :c, :cpp, PARSER...], locks = ["determinism_test"], toolchain = true),
    T("test_conflict_trap_fixture.jl", :dev, [:dwarf, :c, :cpp, :ParseDwarfDump, :DwarfRecords],
      locks = ["conflict_trap_test", "conflict_trap_c_test"]),
    T("test_cpp_finalizers_live.jl", :dev, [:cpp, :Symbols, :Metadata], locks = ["finalizer_test"]),
    T("test_factory_field_order_live.jl", :dev, [:cpp, :dialect, :Metadata], locks = ["factory_field_test"]),
    T("test_factory_ctor_collisions_live.jl", :dev, [:cpp, :dialect, :Metadata], locks = ["factory_ctor_test"]),
    T("test_virtual_classes_live.jl", :dev, [:dwarf, :cpp, :dialect, :ParseDwarfDump, :Metadata],
      locks = ["virtual_class_test"], toolchain = true),
    T("test_pure_virtual_live.jl", :dev, [:build, :dwarf, :cpp, :dialect, :Symbols, :ForcedUnitPlans, :DwarfDump],
      locks = ["pure_virtual_test"], toolchain = true),
    # An override whose declaration carries no DW_AT_virtuality (concurrencpp's manual_executor).
    T("test_override_virtuality_live.jl", :dev, [:build, :dwarf, :cpp, :ForcedUnitPlans],
      locks = ["override_virtuality_test"], toolchain = true),
    # A virtual member taking or returning a record by value, called through the base.
    T("test_virtual_record_dispatch_live.jl", :dev,
      [:build, :dwarf, :cpp, :dialect, :Demangle, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits,
       :ParseDwarfDump, :Metadata],
      locks = ["virtual_record_test"]),
    # An object held as a pointer to a base class, ended through its own destructor (leveldb's DB).
    T("test_delete_base_live.jl", :dev,
      [:build, :dwarf, :cpp, :dialect, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :GeneratedUnits, :Metadata],
      locks = ["delete_base_test"], toolchain = true),
    T("test_variant_value_live.jl", :dev, [:dwarf, :cpp, :DwarfRecords, :ParseDwarfDump], locks = ["variant_value_test"], toolchain = true),
    T("test_toolchain_byvalue_live.jl", :dev, [:dwarf, :cpp, :DwarfRecords], locks = ["toolchain_byvalue_test"], toolchain = true),
    # Records whose members are const-qualified, by value (llama.cpp's LLM_TN_IMPL).
    T("test_const_members_live.jl", :dev, [:build, :cpp, :dialect], locks = ["const_member_test"]),
    # Which functions a call may reach at all: C linkage that may throw, and
    # symbols with no debug information.
    T("test_c_linkage_unwind_live.jl", :dev, [:build, :cpp, :dialect, :IRFacts, :Metadata], locks = ["c_linkage_unwind_test"]),
    # What a `<name>_ptr` function returned, at a `void*`.
    T("test_cstring_void_live.jl", :dev, [:build, :c, :cpp, :dialect], locks = ["cstring_void_test"]),
    T("test_cstring_params_live.jl", :dev, [:build, :c, :cpp, :dialect, :TypeMap],
      locks = ["cstring_param_c_test", "cstring_param_cpp_test"]),
    # A `char*` that points into a string argument (strchr, strcpy), on both plain ccall paths and the varargs one.
    T("test_blocking_live.jl", :dev, [:build, :c, :cpp],
      locks = ["blocking_test"]),
    T("test_lengths_live.jl", :dev, [:build, :c, :cpp, :dialect],
      locks = ["lengths_test"]),
    T("test_cstring_return_live.jl", :dev, [:build, :c, :cpp],
      locks = ["cstring_return_c_test", "cstring_return_cpp_test"]),
    # A library's `expf` is the one it was linked with, not Julia's, whichever wrapper opens it.
    T("test_library_open_live.jl", :dev, [:build, :c, :cpp, :dialect, :Library], locks = ["deepbind_test"], toolchain = true),
    # A callback that leaves through a wrapper by longjmp (Lua's error path).
    T("test_longjmp_wrappers_live.jl", :dev, [:build, :c], locks = ["longjmp_wrapper_test"]),
    T("test_alias_signatures_live.jl", :dev, [:build, :c, :cpp, :Symbols, :DwarfDump, :Metadata],
      locks = ["alias_signature_test", "alias_signature_cpp_test"]),
    # A static function of an exported one's name in another file, C and C++.
    T("test_static_shares_export_live.jl", :dev, [:build, :dwarf, :c, :cpp, PARSER...],
      locks = ["static_name_test", "static_name_cpp_test"], toolchain = true),
    T("test_convenience_overloads.jl", :dev, [:cpp], locks = ["convenience_overload_test"]),
    T("test_anonymous_unions.jl", :dev, [:c], locks = ["c_abomination_test"], after = ["fixture:c_abomination_test"]),
    # Graph mode.
    T("test_graph_build_live.jl", :dev, [:graph, :Library], locks = ["graph_build_test"]),
    T("test_graph_generators_live.jl", :dev, [:graph], locks = ["graph_generators_test"]),
    T("test_graph_mode_live.jl", :dev, [:graph, :Cache, :DwarfDump], locks = ["graph_mode_test"]),
    # A graph library's generated units: forced, ownership, thread-local.
    T("test_graph_units_live.jl", :dev,
      [:graph, :build, :cpp, :dialect, :Cache, :Symbols, :UnitTools, :ForcedUnitPlans, :ForcedUnit, :TlsUnit,
       :GeneratedUnits, :DwarfDump],
      locks = ["graph_units_test"]),
    # Templates and header-only functions a graph recipe asks for, per library.
    T("test_graph_types_live.jl", :dev,
      [:graph, :build, :cpp, :Cache, :CompileIR, :Library, :Symbols, :UnitTools, :FirstPassUnits, :StlMethods,
       :GeneratedUnits, :DwarfDump],
      locks = ["graph_types_test"]),
    T("test_graph_run_tree_live.jl", :dev, [:graph], locks = ["runtree_test"]),
    # Libraries the project's build does not call lib<target>.so (OUTPUT_NAME,
    # VERSION), and one with nothing to call.
    T("test_graph_names_live.jl", :dev, [:graph], locks = ["graph_names_test"]),
    T("test_graph_project_targets_live.jl", :dev, [:graph], locks = ["project_targets_test"]),
    T("test_cross_library_types_live.jl", :dev, [:graph, :cpp, :DwarfRecords, :Metadata], locks = ["xlib_test"]),
    # The Rust front end, with cargo.
    T("test_rust_build_live.jl", :dev, [:rust, :build, PIPELINE...], locks = ["rust_test"]),
    T("test_rust_thunks_live.jl", :dev, [:rust, :dialect, :Library, :Symbols, :DwarfDump], locks = ["rust_test"], toolchain = true),
    T("test_rust_wrap_live.jl", :dev, [:rust, :dialect, :build], locks = ["rust_test"]),
]

# Quarantined: Tier 1's own suites (CLAUDE.md). Wired into no suite on purpose;
# runtests.jl checks they exist and that nothing lists them.
const EXPERIMENTAL = ["test_static_promotion.jl", "test_slicer.jl", "test_tier1_dispatch.jl",
                      "test_tier1_alias_binding.jl", "test_ir_sanitize_globals.jl"]

# The whole repository is one change for these: a diff that touches them runs
# every suite it asks for.
const EVERYTHING_PATHS = ["Project.toml", "Manifest.toml", "deps/", "test/support/", "test/run.jl",
                          "test/suites.jl", "test/runtests.jl", "test/unit.jl", "test/devtests.jl",
                          ".github/", "src/RepliBuild.jl"]
# Paths no test depends on: documentation, the changelog, the rulebook, repo metadata.
const NOTHING_PATHS = ["docs/", "README.md", "CHANGELOG.md", "CLAUDE.md", "LICENSE", ".gitignore",
                       ".claude/", ".gitattributes", "examples/"]

const GRAPH_FILES = ("src/Builder/MultiLib/BuildGraph.jl", "src/Builder/MultiLib/CMakeGraph.jl",
                     "src/Builder/MultiLib/GraphGenerators.jl", "src/Builder/MultiLib/GraphRunTree.jl",
                     "src/Builder/MultiLib/GraphBuild.jl", "src/Builder/MultiLib/GraphMode.jl")
const DWARF_FILES = ("src/Builder/Compiler.jl", "src/Builder/DWARFParser.jl")
const DWARF_READER_FILES = ("src/Builder/LibDW.jl",)
const RUST_FILES = ("src/Builder/Rust/RustBuild.jl", "src/Builder/Rust/RustABI.jl",
                    "src/Builder/Rust/RustDWARF.jl", "src/Builder/Rust/RustGlue.jl",
                    "src/IRGen/RustThunks.jl", "src/Runtime/RustRuntime.jl", "src/Wrapper/Rust/GeneratorRust.jl")

"""
    areas_of_path(path) -> Vector{Symbol} | :all | Symbol[]

The areas a change to `path` (repository-relative, `/`-separated) exercises.
`:all` for a path everything depends on, an empty vector for a path no test
needs to run for (docs, the Hub guide). Graph files are `:graph` alone and the
Rust front end's files `:rust` alone (its tests also list `:build`, for the
build's seams they read: the symbol table, the DWARF dumper, the `define`-line
readers). A file of `module Compiler` (`src/Builder/Compiler/`) is the area
named as it is and `:pipeline`, and its three parser files `:dwarf` too; the
module's header `Compiler.jl` and `DWARFParser.jl` are `:dwarf`, `:build` and
both generators; the libdw reader `LibDW.jl` is `:dwarf` and `:build` (its own
tests are `:dwarf`; the default reader is readelf, so no generator's);
the other builder files are `:build`; the shared generator code is both
generators; IRGen and the dialect are `:dialect` and `:cpp`; what a generated
wrapper calls at run time (`src/Runtime/`) is both generators, its Rust file
`:rust`.
"""
function areas_of_path(path::AbstractString)
    p = replace(String(path), '\\' => '/')
    any(e -> p == e || startswith(p, e), EVERYTHING_PATHS) && return :all
    any(e -> p == e || startswith(p, e), NOTHING_PATHS) && return Symbol[]
    p in GRAPH_FILES && return [:graph]
    p in RUST_FILES && return [:rust]
    p in DWARF_FILES && return [:dwarf, :build, :c, :cpp]
    p in DWARF_READER_FILES && return [:dwarf, :build]
    if startswith(p, "src/Builder/Compiler/")
        own = Symbol(first(splitext(basename(p))))
        return own in COMPILER_DWARF ? [own, :dwarf, :pipeline] : [own, :pipeline]
    end
    startswith(p, "src/Builder/") && return [:build]
    startswith(p, "src/Wrapper/C/") && return [:c]
    startswith(p, "src/Wrapper/Cpp/") && return [:cpp]
    startswith(p, "src/Wrapper/") && return [:c, :cpp]
    startswith(p, "src/IRGen/") && return [:dialect, :cpp]
    startswith(p, "src/mlir/") && return [:dialect, :cpp]
    startswith(p, "src/Debug/") && return [:cpp]
    startswith(p, "src/Runtime/") && return [:c, :cpp]
    startswith(p, "src/") && return :all
    endswith(p, ".md") && return Symbol[]
    startswith(p, "test/") && return Symbol[]      # test files select themselves (run.jl)
    return :all
end

# ── A change to this file ────────────────────────────────────────────────────
# This file is a path everything depends on (`EVERYTHING_PATHS`), and every
# change that adds a test adds a line to it: `--changed` then ran every job for
# a one-function fix (2026-12-13). A change that only adds or edits entries of
# `TESTS` says exactly which files it is about, so it selects those.

"Every `LineNumberNode` of a parsed text made `nothing`, so two texts compare by their code alone."
_no_lines(x) = x isa LineNumberNode ? nothing : x isa Expr ? Expr(x.head, Any[_no_lines(a) for a in x.args]...) : x

"""
    _suites_parts(text) -> Union{Nothing,NamedTuple}

This file's text as `entries` (test file => its `T(…)` entry of `TESTS`, as
parsed code) and `rest` (every other statement, with a marker where `TESTS`
is). `nothing` for a text that does not parse, has no `const TESTS =
TestFile[…]` of `T("file", …)` entries (`_entry_file`), has two, or lists a
file twice.
"""
function _suites_parts(text::AbstractString)
    ex = try
        Meta.parseall(String(text))
    catch
        return nothing
    end
    (ex isa Expr && ex.head === :toplevel) || return nothing
    any(a -> a isa Expr && a.head in (:error, :incomplete), ex.args) && return nothing
    entries = Dict{String,Any}()
    rest = Any[]
    found = false
    for stmt in ex.args
        stmt isa LineNumberNode && continue
        list = _tests_list(stmt)
        if list === nothing
            push!(rest, _no_lines(stmt))
            continue
        end
        found && return nothing
        found = true
        for e in list
            e isa LineNumberNode && continue
            (e isa Expr && e.head === :call && length(e.args) >= 2 && e.args[1] === :T) || return nothing
            file = _entry_file(first(a for a in e.args[2:end] if !(a isa Expr && a.head === :parameters)))
            (file === nothing || haskey(entries, file)) && return nothing
            entries[file] = _no_lines(e)
        end
        push!(rest, :TESTS)
    end
    return found ? (entries = entries, rest = rest) : nothing
end

"The file an entry names, as `TestFile.file` has it: a string, or `joinpath` of strings (a file in a fixture's folder); else `nothing`."
function _entry_file(a)
    a isa String && return a
    (a isa Expr && a.head === :call && a.args[1] === :joinpath && length(a.args) > 1 &&
     all(x -> x isa String, a.args[2:end])) || return nothing
    return joinpath(a.args[2:end]...)
end

"The entries of `const TESTS = TestFile[…]` when `stmt` is that statement, else `nothing`."
function _tests_list(stmt)
    (stmt isa Expr && stmt.head === :const && length(stmt.args) == 1) || return nothing
    a = stmt.args[1]
    (a isa Expr && a.head === :(=) && a.args[1] === :TESTS) || return nothing
    v = a.args[2]
    (v isa Expr && v.head in (:ref, :typed_vcat) && !isempty(v.args) && v.args[1] === :TestFile) || return nothing
    return v.args[2:end]
end

"""
    suites_entries_changed(before, after) -> Union{Nothing,Vector{String}}

What a change to this file selects, from its text `before` and `after`: the
test files whose `TESTS` entry is new or reads differently (its suite, areas,
locks, `after` jobs or timeout), when entries are all that changed. `nothing`
when anything else did (a fixture, the change map, a constant, the entry
type, a docstring), which selects everything, as any change to this file did
before. Both texts are compared as parsed code, so a comment, a blank line or
an entry wrapped over other lines is no change. An entry that was removed
selects nothing: its file is gone, or the pkg suite's wiring guard names it.
"""
function suites_entries_changed(before::AbstractString, after::AbstractString)
    a = _suites_parts(before)
    b = _suites_parts(after)
    (a === nothing || b === nothing) && return nothing
    a.rest == b.rest || return nothing
    return sort!(String[f for (f, e) in b.entries if get(a.entries, f, nothing) != e])
end
