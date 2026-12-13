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
#   :build    the build engine: Compiler (less DWARF), BuildBridge, LLVMEnvironment,
#             Discovery, DependencyResolver, ConfigurationManager, PackageRegistry,
#             SysConfigGen, VisibilityProbe, ThunkBuilder, the package root
#   :dwarf    DWARF extraction: Compiler's parser, DWARFParser
#   :c        GeneratorC and the shared generator code (Utils, Generator, DispatchLogic)
#   :cpp      GeneratorCpp, the shared generator code, IRGen, Debug
#   :dialect  src/mlir and IRGen: the JLCS dialect and the IR it is fed
#   :graph    BuildGraph, CMakeGraph, GraphGenerators, GraphRunTree, GraphBuild, GraphMode
#   :rust     the Rust front end: RustBuild, RustABI, RustDWARF, RustGlue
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
# its own directory. `test/support/fixture.jl <name>` runs one.
struct Fixture
    name::String
    label::String
    areas::Vector{Symbol}
    curated::Dict{String,Any}   # [section][key] = value, seeded after discover
end

const FIXTURES = Fixture[
    Fixture("stress_test", "Stress Test (numerics, vtable, RAII, MLIR)", [:cpp, :dialect], Dict()),
    Fixture("mi_test", "Multiple Inheritance (two-base layout, upcasts)", [:cpp, :dialect], Dict()),
    Fixture("vi_test", "Virtual Inheritance (diamond, dynamic vbase upcasts)", [:cpp, :dialect], Dict()),
    Fixture("stl_test", "STL Templates (vector, string, map)", [:cpp, :dialect],
            Dict("types" => Dict("templates" => ["std::vector<int>", "std::string", "std::map<int, int>",
                                                 "std::vector<stl_test::Pt64>"],
                                 "template_headers" => ["<vector>", "<string>", "<map>", "stl_api.h"]),
                 # Both instantiations of `stl_test::scaled<T>` bound as one
                 # overload set `scaled` (verify.jl, test_function_name_derivation.jl).
                 "wrap" => Dict("rename" => Dict("stl_test_scaled_*" => "scaled")))),
    Fixture("c_test", "C Fundamentals (structs, enums, LTO, packed, unions)", [:c, :build], Dict()),
    Fixture("c_abomination_test", "C Edge Cases (opaque structs, nested callbacks)", [:c], Dict()),
    Fixture("callback_test", "Callbacks (Julia ↔ C++)", [:cpp, :dialect], Dict()),
]

const TESTS = TestFile[
    # ── unit: toolchain-free regression tests (runtests.jl's old include list) ──
    T("test_ingest.jl", :unit, [:build]),
    T("test_registry.jl", :unit, [:build]),
    T("test_clean.jl", :unit, [:build]),
    T("test_discover_without_llvm.jl", :unit, [:build]),
    T("test_user_messages.jl", :unit, [:build]),
    T("test_varargs_emission.jl", :unit, [:c]),
    T("test_varargs_any_refused.jl", :unit, [:c, :cpp]),
    T("test_member_offset_names.jl", :unit, [:c, :cpp]),
    T("test_over_aligned_records.jl", :unit, [:c, :cpp, :dialect]),
    T("test_wrapper_text_layout.jl", :unit, [:c, :cpp]),
    T("test_bitflag_enum_params.jl", :unit, [:c]),
    T("test_anon_enum_constants.jl", :unit, [:build, :c, :cpp]),
    T("test_toml_preservation.jl", :unit, [:build]),
    T("test_compile_visibility.jl", :unit, [:build]),
    T("test_dwarf_version_flag.jl", :unit, [:build, :dwarf, :graph]),
    T("test_c_generator_policies.jl", :unit, [:c]),
    T("test_cstring_params.jl", :unit, [:c, :cpp]),
    T("test_cstring_arg_roots.jl", :unit, [:c, :cpp]),
    T("test_char_bitfield_emission.jl", :unit, [:c, :cpp]),
    T("test_c_sret_classification.jl", :unit, [:c]),
    T("test_record_natural_layout.jl", :unit, [:c, :cpp]),
    T("test_cpp_mutable_records.jl", :unit, [:cpp]),
    T("test_blob_member_names.jl", :unit, [:c, :cpp]),
    T("test_cpp_finalizers.jl", :unit, [:cpp]),
    T("test_factory_field_order.jl", :unit, [:cpp]),
    T("test_factory_ctor_collisions.jl", :unit, [:cpp]),
    T("test_structor_variants.jl", :unit, [:dwarf, :cpp]),
    T("test_virtual_dispatch.jl", :unit, [:cpp, :dialect]),
    T("test_pure_virtual_methods.jl", :unit, [:build, :dwarf, :cpp, :dialect]),
    T("test_virtual_record_dispatch.jl", :unit, [:build, :cpp, :dialect]),
    T("test_dwarf_member_sizes.jl", :unit, [:dwarf]),
    T("test_shim_header_guard.jl", :unit, [:build, :c]),
    T("test_shim_defines.jl", :unit, [:build, :c]),
    T("test_stl_extract.jl", :unit, [:cpp]),
    T("test_header_enum_provenance.jl", :unit, [:build, :c, :cpp]),
    T("test_dep_cache.jl", :unit, [:build]),
    T("test_dep_submodules.jl", :unit, [:build]),
    T("test_git_progress.jl", :unit, [:build]),
    T("test_dep_archive.jl", :unit, [:build]),
    T("test_wrapper_type_bindings.jl", :unit, [:c, :cpp]),
    T("test_struct_layout.jl", :unit, [:dialect, :cpp]),
    T("test_template_members.jl", :unit, [:dialect, :cpp]),
    T("test_toolchain_records.jl", :unit, [:dwarf, :cpp]),
    T("test_memberless_records.jl", :unit, [:dwarf, :cpp]),
    T("test_coroutine_frames.jl", :unit, [:dwarf, :build, :cpp]),
    T("test_inline_constructors.jl", :unit, [:build, :dwarf, :cpp]),
    T("test_nested_type_aliases.jl", :unit, [:cpp]),
    T("test_inline_methods.jl", :unit, [:build, :dwarf, :cpp]),
    T("test_abi_tagged_inline_methods.jl", :unit, [:build, :cpp]),
    T("test_forced_unit_definitions.jl", :unit, [:build, :cpp]),
    T("test_default_args.jl", :unit, [:build, :cpp]),
    T("test_default_arg_overloads.jl", :unit, [:build, :cpp]),
    T("test_visible_records.jl", :unit, [:build, :cpp]),
    T("test_instantiate.jl", :unit, [:build, :cpp]),
    T("test_template_members_hidden.jl", :unit, [:build, :cpp]),
    T("test_header_sources.jl", :unit, [:build, :c, :cpp]),
    T("test_std_strings.jl", :unit, [:dwarf, :cpp]),
    T("test_string_keep.jl", :unit, [:cpp]),
    T("test_load_check.jl", :unit, [:build, :cpp]),
    T("test_record_scope.jl", :unit, [:dwarf, :cpp]),
    T("test_integer_width_overloads.jl", :unit, [:cpp]),
    T("test_tier2_typed_dispatch.jl", :unit, [:cpp]),
    T("test_const_twins.jl", :unit, [:cpp]),
    T("test_const_twin_shapes.jl", :unit, [:cpp]),
    T("test_cpp_return_resolution.jl", :unit, [:cpp]),
    T("test_unheld_float_traps.jl", :unit, [:dialect, :cpp]),
    T("test_iterator_returns.jl", :unit, [:c, :cpp]),
    T("test_typed_pointer_returns.jl", :unit, [:c, :cpp]),
    T("test_type_mapping.jl", :unit, [:dwarf, :c, :cpp, :dialect]),
    T("test_pointer_references.jl", :unit, [:dwarf, :cpp]),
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
    T("test_function_name_derivation.jl", :unit, [:c, :cpp]),
    T("test_underscore_names.jl", :unit, [:c, :cpp]),
    T("test_name_screen.jl", :unit, [:c, :cpp]),
    T("test_type_name_collisions.jl", :unit, [:c, :cpp]),
    T("test_local_entity_names.jl", :unit, [:dwarf]),
    # A symbol the in-process demangler refuses (clang's `Tn`) goes to llvm-cxxfilt.
    T("test_demangle_fallback.jl", :unit, [:build, :dwarf, :c, :cpp]),
    T("test_symbol_hygiene.jl", :unit, [:build, :cpp]),
    T("test_config_surface.jl", :unit, [:build]),
    T("test_exclude_symbols.jl", :unit, [:build, :c, :cpp]),
    T("test_surface_types.jl", :unit, [:c, :cpp]),
    T("test_json_mmap_hygiene.jl", :unit, [:build]),
    T("test_cxx_personality.jl", :unit, [:dialect]),
    T("test_c_bucket_sysroot.jl", :unit, [:build]),
    T("test_c_bucket_pipe.jl", :unit, [:build]),
    T("test_llp64_widths.jl", :unit, [:dialect, :cpp]),
    T("test_windows_port.jl", :unit, [:build, :cpp]),
    T("test_thunk_manifest.jl", :unit, [:cpp]),
    T("test_stl_table_matching.jl", :unit, [:build, :cpp]),
    T("test_jit_runtime_symbols.jl", :unit, [:build, :cpp]),
    T("test_signal_guard.jl", :unit, [:cpp]),
    T("test_libcxx_exports.jl", :unit, [:build, :cpp]),
    T("test_platform_overlay.jl", :unit, [:build]),
    T("test_portable_paths.jl", :unit, [:build]),
    T("test_codegen_flags.jl", :unit, [:build]),
    T("test_ir_sanitize_globals.jl", :unit, [:build]),
    T("test_response_files.jl", :unit, [:build]),
    T("test_tools_resolver.jl", :unit, [:build]),
    T("test_hub_sweep_tool.jl", :unit, [:build]),
    T("test_cpp_type_matrix_tool.jl", :unit, [:cpp]),
    T("test_bundled_linker.jl", :unit, [:build]),
    T("test_libdw_reader.jl", :unit, [:dwarf]),
    T("test_cpp_globals.jl", :unit, [:dwarf, :cpp]),
    T("test_tls_globals.jl", :unit, [:build, :dwarf, :c, :cpp]),
    T("test_jlcs_library.jl", :unit, [:build, :dialect]),
    T("test_jlcs_abi_version.jl", :unit, [:build, :dialect]),
    T("test_jlcs_soname.jl", :unit, [:build, :dialect]),
    T("test_deps_build_gate.jl", :unit, [:build, :dialect]),
    T("test_ownership_unit.jl", :unit, [:build, :cpp, :dialect]),
    T("test_cxx_objects.jl", :unit, [:cpp, :dialect]),
    T("test_template_dtor_thunks.jl", :unit, [:build, :cpp, :dialect]),
    T("test_std_function.jl", :unit, [:build, :cpp, :dialect]),
    T("test_std_function_calls.jl", :unit, [:cpp, :dialect]),
    T("test_string_members.jl", :unit, [:cpp]),
    T("test_text_views.jl", :unit, [:cpp]),
    T("test_vectors.jl", :unit, [:build, :cpp]),
    T("test_stdarray.jl", :unit, [:build, :cpp]),
    T("test_member_static.jl", :unit, [:cpp]),
    T("test_member_receivers.jl", :unit, [:cpp]),
    T("test_derived_refs.jl", :unit, [:cpp]),
    T("test_overload_dispatch.jl", :unit, [:cpp]),
    T("test_base_same_name.jl", :unit, [:cpp]),
    T("test_argument_names.jl", :unit, [:c, :cpp]),
    T("test_identifier_names.jl", :unit, [:c, :cpp]),
    T("test_enum_legacy_names.jl", :unit, [:c]),
    T("test_padding_class.jl", :unit, [:c]),
    T("test_cpp_varargs_byvalue.jl", :unit, [:cpp]),
    T("test_cpp_padding_class.jl", :unit, [:cpp]),
    T("test_llvm_tool_table.jl", :unit, [:build]),
    T("test_llvm_prefix_search.jl", :unit, [:build]),
    T("test_doctor_llvm_probe.jl", :unit, [:build]),
    T("test_llvm_env_isolation.jl", :unit, [:build]),
    T("test_toolchain_advice.jl", :unit, [:build]),
    T("test_project_hash.jl", :unit, [:build]),
    T("test_compile_never_ran.jl", :unit, [:build]),
    T("test_toolchain_switch.jl", :unit, [:build, :c]),
    T("test_noexcept_routing.jl", :unit, [:cpp]),
    T("test_c_linkage_unwind.jl", :unit, [:build, :c, :cpp]),
    T("test_alias_signatures.jl", :unit, [:build, :c, :cpp]),
    T("test_by_value_crossing.jl", :unit, [:dialect, :cpp]),
    T("test_template_arg_records.jl", :unit, [:build, :dialect, :cpp]),
    T("test_placeholder_references.jl", :unit, [:cpp]),
    T("test_byvalue_class_temporaries.jl", :unit, [:dialect, :cpp]),
    T("test_packed_layout.jl", :unit, [:dialect, :cpp]),
    T("test_thunk_byte_regions.jl", :unit, [:dialect, :cpp]),
    T("test_const_members.jl", :unit, [:cpp, :dialect]),
    T("test_sysv_record_abi.jl", :unit, [:dialect, :cpp]),
    T("test_aapcs64_record_abi.jl", :unit, [:dialect, :c, :cpp]),
    T("test_simd_vectors.jl", :unit, [:dwarf, :c, :cpp]),
    T("test_emission_determinism.jl", :unit, [:dwarf, :c, :cpp]),
    T("test_function_pointer_types.jl", :unit, [:c, :cpp]),
    T("test_conflicted_names.jl", :unit, [:dwarf, :c, :cpp]),
    T("test_scoped_names.jl", :unit, [:dwarf, :cpp]),
    T("test_build_graph.jl", :unit, [:graph]),
    T("test_cmake_graph.jl", :unit, [:graph]),
    T("test_graph_build.jl", :unit, [:graph]),
    T("test_graph_generators.jl", :unit, [:graph]),
    T("test_graph_run_tree.jl", :unit, [:graph]),
    T("test_graph_project_targets.jl", :unit, [:graph]),
    T("test_graph_mode.jl", :unit, [:graph, :dwarf]),
    T("test_graph_units.jl", :unit, [:graph, :build]),
    T("test_forced_unit_reach.jl", :unit, [:build, :cpp]),
    T("test_heap_objects.jl", :unit, [:build, :cpp]),
    # The Rust front end, on vendored dumps and IR (test/fixtures/rust).
    T("test_rust_abi.jl", :unit, [:rust, :build]),
    T("test_rust_dwarf.jl", :unit, [:rust]),
    T("test_rust_config.jl", :unit, [:rust, :build]),
    T("test_rust_thunks.jl", :unit, [:rust]),
    T("test_rust_wrap.jl", :unit, [:rust]),
    T("test_rust_glue.jl", :unit, [:rust, :build]),
    T("test_rust_discover.jl", :unit, [:rust, :build]),
    T("test_doctor_rust.jl", :unit, [:rust, :build]),
    T("test_cross_library_types.jl", :unit, [:graph, :c, :cpp]),

    # ── dev: compiles, links or JITs ─────────────────────────────────────────
    # The pipeline end to end on stress_test, and ingest on c_test's library.
    T("test_pipeline_live.jl", :dev, [:build], locks = ["stress_test"], after = ["fixture:stress_test"], toolchain = true),
    T("test_jit_runtime_symbols_live.jl", :dev, [:build, :cpp], locks = ["stl_test"], after = ["fixture:stl_test"], toolchain = true),
    T("test_signal_guard_live.jl", :dev, [:cpp], locks = ["signal_guard_test"], toolchain = true),
    T("test_ingest_live.jl", :dev, [:build, :c], locks = ["c_test"], after = ["fixture:c_test"]),
    T("test_registry_local_first.jl", :dev, [:build], locks = ["c_test"], after = ["fixture:c_test"]),
    # The dialect: templates, exceptions, unwinding, AOT, invariants, producers, ABI.
    T("test_mlir_templates.jl", :dev, [:dialect], toolchain = true),
    T(joinpath("callback_test", "test_exceptions.jl"), :dev, [:cpp, :dialect],
      locks = ["callback_test"], after = ["fixture:callback_test"], toolchain = true),
    T("test_jit_unwind.jl", :dev, [:dialect], toolchain = true),
    T("test_aot_thunks.jl", :dev, [:cpp, :dialect], locks = ["aot_test"], toolchain = true),
    T("test_jlcs_invariants.jl", :dev, [:dialect], toolchain = true),
    T("test_jlcs_artifact_live.jl", :dev, [:dialect], toolchain = true),
    T("test_jlcs_abi_live.jl", :dev, [:dialect], toolchain = true),
    T("test_jlcs_soname_live.jl", :dev, [:dialect], toolchain = true),
    T("test_ownership_unit_live.jl", :dev, [:build, :cpp], locks = ["ownership_test"]),
    T("test_cxx_objects_live.jl", :dev, [:cpp, :dialect], locks = ["ownership_test"]),
    T("test_smart_pointee_live.jl", :dev, [:build, :cpp, :dialect], locks = ["smart_pointee_test"]),
    T("test_template_dtor_thunks_live.jl", :dev, [:build, :cpp, :dialect], locks = ["template_dtor_test"]),
    T("test_template_instance_ownership_live.jl", :dev, [:build, :cpp], locks = ["template_owned_test"]),
    T("test_std_function_live.jl", :dev, [:build, :cpp, :dialect], locks = ["std_function_test"], toolchain = true),
    T("test_string_members_live.jl", :dev, [:build, :cpp], locks = ["string_members_test"]),
    T("test_text_views_live.jl", :dev, [:build, :cpp], locks = ["text_views_test"]),
    T("test_vectors_live.jl", :dev, [:build, :cpp], locks = ["vectors_test"]),
    T("test_stdarray_live.jl", :dev, [:build, :cpp], locks = ["stdarray_test"]),
    T("test_const_twins_live.jl", :dev, [:build, :cpp], locks = ["const_twin_test"]),
    T("test_member_static_live.jl", :dev, [:build, :cpp], locks = ["member_static_test"]),
    T("test_member_receivers_live.jl", :dev, [:build, :cpp], locks = ["member_receivers_test"]),
    T("test_derived_refs_live.jl", :dev, [:build, :cpp], locks = ["derived_refs_test"]),
    T("test_overload_dispatch_live.jl", :dev, [:build, :cpp], locks = ["overload_dispatch_test"]),
    T("test_underscore_names_live.jl", :dev, [:build, :cpp], locks = ["underscore_names_test"]),
    T("test_base_same_name_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["base_same_name_test"]),
    T("test_scoped_names_live.jl", :dev, [:dwarf, :cpp], locks = ["scoped_names_test"], toolchain = true),
    T("test_void_typedef_live.jl", :dev, [:dwarf, :cpp], locks = ["void_typedef_test"]),
    T("test_win64_abi.jl", :dev, [:dialect], toolchain = true),
    T("test_jlcs_producers.jl", :dev, [:dialect], toolchain = true),
    T("test_struct_abi.jl", :dev, [:dialect, :cpp], toolchain = true),
    T("test_sysv_abi_oracle.jl", :dev, [:dialect], toolchain = true),
    T("test_aapcs64_abi_spec.jl", :dev, [:dialect], toolchain = true),
    T("test_sysv_live.jl", :dev, [:dialect, :cpp], locks = ["sysv_live_test"], toolchain = true),
    T("test_register_slot_live.jl", :dev, [:dialect, :cpp], toolchain = true),
    T("test_simd_vectors_live.jl", :dev, [:dwarf, :c, :cpp], locks = ["simd_live_test"], toolchain = true),
    T("test_vector_return_names_live.jl", :dev, [:dwarf, :cpp], locks = ["vector_return_test"], toolchain = true),
    T("test_multilib_jit.jl", :dev, [:cpp], locks = ["mi_test", "vi_test"],
      after = ["fixture:mi_test", "fixture:vi_test"], toolchain = true),
    T("test_debug_inspection.jl", :dev, [:cpp], locks = ["mi_test", "vi_test"],
      after = ["fixture:mi_test", "fixture:vi_test"]),
    # The build engine, live.
    T("test_wrap_surface_guard.jl", :dev, [:build], toolchain = true),
    T("test_visibility_probe.jl", :dev, [:build]),
    T("test_c_inprocess.jl", :dev, [:build, :c], locks = ["c_test"], after = ["fixture:c_test"], toolchain = true),
    T("test_tier1_alias_binding.jl", :dev, [:build], locks = ["tier1_alias_test"], toolchain = true),
    T("test_shim_defines_live.jl", :dev, [:build, :c], locks = ["shim_defines_test"]),
    T("test_cache_invalidation.jl", :dev, [:build]),
    T("test_build_markers_live.jl", :dev, [:build]),
    T("test_hub_sweep_live.jl", :dev, [:build, :c]),
    T("test_reproducible_link.jl", :dev, [:build], toolchain = true),
    T("test_bundled_linker_live.jl", :dev, [:build, :c], toolchain = true),
    T("test_libdw_dwarf_live.jl", :dev, [:dwarf], locks = ["libdw_test"], toolchain = true),
    T("test_bundled_dwarfdump_live.jl", :dev, [:dwarf, :cpp], toolchain = true),
    T("test_dwarf_attribution.jl", :dev, [:dwarf], toolchain = true),
    T("test_sysconfiggen.jl", :dev, [:build]),
    T("test_link_cmdline_limit.jl", :dev, [:build], toolchain = true),
    # By-value records, live, on both tiers.
    T("test_abi_nested.jl", :dev, [:c], locks = ["abi_nested_test"]),
    T("test_c_sret_abi.jl", :dev, [:c], locks = ["c_sret_test"]),
    T("test_cpp_record_routing.jl", :dev, [:cpp], locks = ["cpp_routing_test"]),
    T("test_memberless_live.jl", :dev, [:dwarf, :cpp], locks = ["memberless_test"], toolchain = true),
    T("test_coroutine_frames_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["coroutine_frame_test"], toolchain = true),
    T("test_declared_enum_members_live.jl", :dev, [:dwarf, :dialect, :cpp], locks = ["declared_enum_test"]),
    T("test_inline_ctors_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["inline_ctor_test"], toolchain = true),
    # Header constructors declared always_inline (reactphysics3d's RP3D_FORCE_INLINE).
    T("test_always_inline_ctors_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["always_inline_test"]),
    T("test_simd_union_live.jl", :dev, [:dialect, :cpp], locks = ["simd_union_test"]),
    T("test_narrow_args_live.jl", :dev, [:dialect, :cpp], locks = ["narrow_arg_test"]),
    T("test_char_bitfield_live.jl", :dev, [:c, :cpp, :dialect],
      locks = ["char_bitfield_c_test", "char_bitfield_cpp_test"]),
    T("test_tier2_pointer_args_live.jl", :dev, [:cpp, :dialect], locks = ["pointer_arg_test"]),
    T("test_pointer_references_live.jl", :dev, [:dwarf, :cpp, :dialect], locks = ["pointer_ref_test"]),
    T("test_name_screen_live.jl", :dev, [:c, :cpp, :dialect], locks = ["name_screen_test"]),
    T("test_type_name_collisions_live.jl", :dev, [:build, :c], locks = ["type_name_collision_test"]),
    T("test_field_ctor_shadow_live.jl", :dev, [:build, :c, :cpp], locks = ["field_ctor_shadow_test"]),
    T("test_member_offset_names_live.jl", :dev, [:build, :c, :cpp], locks = ["member_names_test"]),
    T("test_vptr_blob_live.jl", :dev, [:build, :c, :cpp], locks = ["vptr_blob_test"]),
    T("test_over_aligned_records_live.jl", :dev, [:build, :c, :cpp, :dialect], locks = ["over_aligned_test"]),
    T("test_header_enums_live.jl", :dev, [:build, :c, :cpp], locks = ["header_enums_test"]),
    T("test_argument_names_live.jl", :dev, [:build, :c, :cpp], locks = ["argument_names_test"]),
    T("test_identifier_names_live.jl", :dev, [:build, :dwarf, :c, :cpp], locks = ["identifier_names_test"]),
    T("test_padding_class_live.jl", :dev, [:build, :c, :cpp, :dialect], locks = ["padding_class_test"]),
    T("test_cpp_varargs_byvalue_live.jl", :dev, [:build, :cpp, :dialect], locks = ["padding_class_test"]),
    T("test_cpp_padding_class_live.jl", :dev, [:build, :cpp, :dialect], locks = ["padding_class_test"]),
    T("test_wide_enums_live.jl", :dev, [:dwarf, :cpp], locks = ["wide_enum_test"]),
    T("test_type_mapping_live.jl", :dev, [:dwarf, :c, :cpp, :dialect],
      locks = ["typemap_c_test", "typemap_cpp_test"]),
    T("test_nested_type_aliases_live.jl", :dev, [:dwarf, :cpp], locks = ["nested_type_test"]),
    T("test_cpp_globals_live.jl", :dev, [:dwarf, :cpp], locks = ["cpp_globals_test"], toolchain = true),
    # Thread-local globals, read from a second thread.
    T("test_tls_globals_live.jl", :dev, [:build, :dwarf, :c, :cpp], locks = ["tls_global_test"], toolchain = true),
    T("test_inline_methods_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["inline_method_test"]),
    # [wrap] exclude_symbols naming members only the forced unit defines (tomlplusplus's path::begin*).
    T("test_exclude_inline_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["exclude_inline_test"]),
    # A class template specialised on an enumerator, a `short`, a `bool`, an `unsigned` (Boost.Multiprecision's number<>).
    T("test_enum_template_args_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["enum_template_arg_test"]),
    T("test_abi_tagged_inline_methods_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["abi_tag_inline_test"], toolchain = true),
    # Inline members defined in another header than their class's (yaml-cpp's node/impl.h, "-inl.h").
    T("test_inline_other_header_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["inline_other_header_test"], toolchain = true),
    # A header that defines functions (fmt's format-inl.h, clipper2's clipper.export.h) and the forced unit.
    T("test_defining_headers_live.jl", :dev, [:build, :cpp], locks = ["defining_header_test"]),
    T("test_fragment_header_live.jl", :dev, [:build, :cpp], locks = ["fragment_header_test"]),
    T("test_default_args_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["default_arg_test"], toolchain = true),
    # A shorter call that compiles only as another overload (Imath's half, tinygltf's Value).
    T("test_default_arg_overloads_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["default_overload_test"]),
    T("test_visible_records_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["visible_record_test"]),
    T("test_instantiate_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["instantiate_test"]),
    # A [types] templates entry's members under -fvisibility=hidden, and an instance only that unit names.
    T("test_template_members_hidden_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["template_hidden_test"], toolchain = true),
    T("test_tn_names_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["tn_template_test"], toolchain = true),
    # A plain overload beside a function template, in the forced unit and in [types] instantiate.
    T("test_overload_template_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["overload_template_test"]),
    T("test_header_sources_live.jl", :dev, [:build, :c, :cpp], locks = ["header_sources_test"]),
    T("test_sret_in_caller_buffer.jl", :dev, [:dialect, :cpp], locks = ["sret_inplace_test"], toolchain = true),
    T("test_string_keep_live.jl", :dev, [:build, :dialect, :cpp], locks = ["string_keep_test"]),
    T("test_single_load_live.jl", :dev, [:build, :cpp], locks = ["single_load_test"]),
    T("test_template_arg_records_live.jl", :dev, [:build, :dialect, :cpp], locks = ["tmplarg_records_test"]),
    T("test_const_tmplarg_records_live.jl", :dev, [:build, :dialect, :cpp], locks = ["const_tmplarg_test"]),
    T("test_iterator_returns_live.jl", :dev, [:dwarf, :cpp, :dialect], locks = ["iterator_return_test"]),
    T("test_placeholder_references_live.jl", :dev, [:dialect, :cpp], locks = ["placeholder_refs_test"]),
    T("test_byvalue_class_live.jl", :dev, [:dialect, :cpp], locks = ["byvalue_class_test"]),
    T("test_unemitted_copy_live.jl", :dev, [:build, :dialect, :cpp], locks = ["made_temp_test"]),
    T("test_determinism_fixture.jl", :dev, [:dwarf, :c, :cpp], locks = ["determinism_test"], toolchain = true),
    T("test_conflict_trap_fixture.jl", :dev, [:dwarf, :c, :cpp],
      locks = ["conflict_trap_test", "conflict_trap_c_test"]),
    T("test_cpp_finalizers_live.jl", :dev, [:cpp], locks = ["finalizer_test"]),
    T("test_factory_field_order_live.jl", :dev, [:cpp, :dialect], locks = ["factory_field_test"]),
    T("test_factory_ctor_collisions_live.jl", :dev, [:cpp, :dialect], locks = ["factory_ctor_test"]),
    T("test_virtual_classes_live.jl", :dev, [:dwarf, :cpp, :dialect], locks = ["virtual_class_test"], toolchain = true),
    T("test_pure_virtual_live.jl", :dev, [:build, :dwarf, :cpp, :dialect], locks = ["pure_virtual_test"], toolchain = true),
    # An override whose declaration carries no DW_AT_virtuality (concurrencpp's manual_executor).
    T("test_override_virtuality_live.jl", :dev, [:build, :dwarf, :cpp], locks = ["override_virtuality_test"], toolchain = true),
    # A virtual member taking or returning a record by value, called through the base.
    T("test_virtual_record_dispatch_live.jl", :dev, [:build, :dwarf, :cpp, :dialect], locks = ["virtual_record_test"]),
    T("test_toolchain_byvalue_live.jl", :dev, [:dwarf, :cpp], locks = ["toolchain_byvalue_test"], toolchain = true),
    # Records whose members are const-qualified, by value (llama.cpp's LLM_TN_IMPL).
    T("test_const_members_live.jl", :dev, [:build, :cpp, :dialect], locks = ["const_member_test"]),
    # Which functions a call may reach at all: C linkage that may throw, and
    # symbols with no debug information.
    T("test_c_linkage_unwind_live.jl", :dev, [:build, :cpp, :dialect], locks = ["c_linkage_unwind_test"]),
    T("test_cstring_params_live.jl", :dev, [:build, :c, :cpp, :dialect],
      locks = ["cstring_param_c_test", "cstring_param_cpp_test"]),
    # A callback that leaves through a wrapper by longjmp (Lua's error path).
    T("test_longjmp_wrappers_live.jl", :dev, [:build, :c], locks = ["longjmp_wrapper_test"]),
    T("test_alias_signatures_live.jl", :dev, [:build, :c, :cpp],
      locks = ["alias_signature_test", "alias_signature_cpp_test"]),
    T("test_convenience_overloads.jl", :dev, [:cpp], locks = ["convenience_overload_test"]),
    T("test_anonymous_unions.jl", :dev, [:c], locks = ["c_abomination_test"], after = ["fixture:c_abomination_test"]),
    # Graph mode.
    T("test_graph_build_live.jl", :dev, [:graph], locks = ["graph_build_test"]),
    T("test_graph_generators_live.jl", :dev, [:graph], locks = ["graph_generators_test"]),
    T("test_graph_mode_live.jl", :dev, [:graph], locks = ["graph_mode_test"]),
    # A graph library's generated units: forced, ownership, thread-local.
    T("test_graph_units_live.jl", :dev, [:graph, :build, :cpp, :dialect], locks = ["graph_units_test"]),
    T("test_graph_run_tree_live.jl", :dev, [:graph], locks = ["runtree_test"]),
    # Libraries the project's build does not call lib<target>.so (OUTPUT_NAME,
    # VERSION), and one with nothing to call.
    T("test_graph_names_live.jl", :dev, [:graph], locks = ["graph_names_test"]),
    T("test_graph_project_targets_live.jl", :dev, [:graph], locks = ["project_targets_test"]),
    T("test_cross_library_types_live.jl", :dev, [:graph, :cpp], locks = ["xlib_test"]),
    # The Rust front end, with cargo.
    T("test_rust_build_live.jl", :dev, [:rust, :build], locks = ["rust_test"]),
    T("test_rust_thunks_live.jl", :dev, [:rust, :dialect], locks = ["rust_test"], toolchain = true),
    T("test_rust_wrap_live.jl", :dev, [:rust, :dialect, :build], locks = ["rust_test"]),
]

# Quarantined: Tier 1's own suites (CLAUDE.md). Wired into no suite on purpose;
# runtests.jl checks they exist and that nothing lists them.
const EXPERIMENTAL = ["test_static_promotion.jl", "test_slicer.jl", "test_tier1_dispatch.jl"]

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
readers); the
DWARF sources are `:dwarf` and both generators (they read what they parse);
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
    # `module Compiler`'s files: what Compiler.jl was before it was split.
    startswith(p, "src/Builder/Compiler/") && return [:dwarf, :build, :c, :cpp]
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
