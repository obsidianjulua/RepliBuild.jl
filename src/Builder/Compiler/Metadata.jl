# Compiler/Metadata.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# `extract_compilation_metadata`: symbols and DWARF joined into the metadata,
# signatures inferred from a demangled name, the type registry,
# `save_compilation_metadata`.

# =============================================================================
# METADATA EXTRACTION - The Key to Automatic Wrapping
# =============================================================================

"""
Extract compilation metadata from source files and binary.
This is the core of automatic wrapper generation!
"""
function extract_compilation_metadata(config::RepliBuildConfig, source_files::Vector{String},
                                      binary_path::String;
                                      nounwind::Union{Nothing,Set{String}}=nothing,
                                      byval::Union{Nothing,Dict{String,Vector{Dict{String,Any}}}}=nothing,
                                      inline_constructors::Union{Nothing,AbstractDict}=nothing,
                                      inline_methods::Union{Nothing,AbstractDict}=nothing,
                                      default_arguments::Union{Nothing,AbstractDict}=nothing,
                                      heap_constructors::Union{Nothing,AbstractDict}=nothing,
                                      overrides::Union{Nothing,AbstractDict}=nothing,
                                      thread_locals::Union{Nothing,Set{String}}=nothing,
                                      tls_accessors::Union{Nothing,AbstractVector}=nothing,
                                      ownership::Union{Nothing,AbstractDict}=nothing,
                                      linked_ir=nothing, unit_ir=nothing)::Dict{String,Any}
    # Extract compilation metadata
    # The functions the recipe's `[types] instantiate` names are API whatever
    # namespace they are in (`_instantiated_symbols`, the sidecar the unit
    # wrote): the standard-library screens let them through by symbol.
    instantiated = isempty(config.types.instantiate) ? Set{String}() : _instantiated_symbols(config)
    symbols = extract_symbols_from_binary(binary_path; api = instantiated)

    # Extract return types and struct definitions from DWARF debug info (if available)
    # What the loader can resolve: a toolchain record keeps its layout only for an
    # exported function's or global's by-value crossing (`_promote_toolchain_records!`).
    # Less what `[wrap] exclude_symbols` drops: wrap will not bind it, so it seeds
    # nothing (`_without_excluded_symbols`). `nothing` ("could not look") stays
    # `nothing`, and the parser's fallback seeds every non-std function.
    exported = _runtime_defined_names(binary_path)
    exported === nothing ||
        (exported = _without_excluded_symbols(exported, symbols, config.wrap.exclude_symbols))
    (dwarf_return_types, struct_defs, global_vars, typedef_table, record_abi, pointee_records, type_typedefs) =
        extract_dwarf_return_types(binary_path; exported = exported, api = instantiated,
                                   # the C types the recipe names keep their layout wherever they are declared
                                   named = config.wrap.language == :c ?
                                           Set{String}(_c_record_name(r) for r in config.types.records) : Set{String}(),
                                   # a graph library may have nothing to call (GraphMode.no_surface)
                                   no_functions_ok = config.graph !== nothing)
    # The access of the members whose declaration the link replaced: before
    # anything asks whether a member is public.
    linked_ir === nothing || unit_ir === nothing || _restore_member_access!(record_abi, linked_ir, unit_ir)
    # A `std::string` this DWARF only declares is described by the toolchain
    # it was built with (`_describe_declared_strings!`).
    _describe_declared_strings!(config, record_abi, struct_defs)
    # Whether the wrapper can find the constructor a `std::string` parameter
    # is built with (`constructor_bound`), asked of this binary the way the
    # wrapper asks at run time; where it cannot, step 4d compiles one.
    _mark_string_constructors!(record_abi, names -> _resolves_for_wrapper(binary_path, names))

    # Types are keyed by bare name, so distinct types sharing one (a nested
    # `impl` per class) keep one definition between them; say which names.
    conflicted = sort!([replace(k, r"^__enum__" => "enum ") for (k, v) in struct_defs
                        if get(v, "conflict", false) == true])
    isempty(conflicted) || println("  metadata: ", length(conflicted) == 1 ? "1 type name has" :
                                   "$(length(conflicted)) type names have", " distinct definitions, ",
                                   "one kept for each: ", join(first(conflicted, 8), ", "),
                                   length(conflicted) > 8 ? ", …" : "")
    toolchain = sort!([replace(k, r"^__enum__" => "enum ") for (k, v) in struct_defs
                       if get(v, "toolchain", false) == true])
    isempty(toolchain) || println("  metadata: ", length(toolchain), " toolchain record(s) held or passed ",
                                  "by value, layout kept: ", join(first(toolchain, 6), ", "),
                                  length(toolchain) > 6 ? ", …" : "")

    # Collect struct/enum names for type resolution in function signatures
    sig_struct_names = Set{String}()
    sig_enum_names = Set{String}()
    for (name, info) in struct_defs
        if startswith(name, "__enum__")
            enum_name = replace(name, "__enum__" => "")
            push!(sig_enum_names, enum_name)
        else
            push!(sig_struct_names, name)
        end
    end

    # A default-argument function (`_default_argument_plan`) takes the identity
    # of the member it calls with fewer arguments: its symbol demangles as
    # `Class::f(prefix)`, so name, class and every derivation downstream are
    # the member's own.
    bound_defaults = default_arguments === nothing ? Dict{String,Any}() :
        Dict{String,Any}(String(r["shim"]) => r for r in get(default_arguments, "bound", Any[])
                         if r isa AbstractDict && haskey(r, "shim"))
    for sym in symbols
        r = get(bound_defaults, String(get(sym, "mangled", "")), nothing)
        r === nothing || (sym["demangled"] = String(r["demangled"]))
    end
    # ...and a function that makes an object with `new` (`_heap_constructor_plan`)
    # is `_rb_new_<Class>(prefix)`, a free function: RepliBuild's own, which
    # its wrapper's owning type calls (`Managed<Class>(args…)`).
    bound_heap = heap_constructors === nothing ? Dict{String,Any}() :
        Dict{String,Any}(String(r["shim"]) => r for r in get(heap_constructors, "bound", Any[])
                         if r isa AbstractDict && haskey(r, "shim"))
    for sym in symbols
        r = get(bound_heap, String(get(sym, "mangled", "")), nothing)
        r === nothing && continue
        sym["demangled"] = _heap_function_name(String(r["class"])) * "(" * join(String[String(p) for p in r["parameters"]], ", ") * ")"
    end

    # ...and one that makes an object whose virtual functions are Julia's
    # (`OverrideUnit`) is `_rb_over_<Class>(slots, context, args)`.
    # What else that unit made clang emit is not the library's API.
    _override_unit().own!(symbols, global_vars, overrides)

    # Parse function signatures (basic type inference from symbol names)
    functions = parse_function_signatures(symbols, sig_struct_names, sig_enum_names)

    # Merge DWARF return types and parameters into function metadata (overrides inference)
    address_of = Dict{String,String}(String(s["mangled"]) => String(get(s, "address", "")) for s in symbols)
    by_address = Dict{String,Vector{String}}()      # the exported functions at each address
    for (name, address) in address_of
        push!(get!(() -> String[], by_address, address), name)
    end
    for func in functions
        mangled = func["mangled"]
        # Constructors and destructors are keyed differently on the two sides:
        # the symbol table carries C1/C2/C3 and D0/D1/D2, and clang writes the
        # unified C4/D4 into DW_AT_linkage_name. See `_structor_dwarf_key`.
        dwarf_key = haskey(dwarf_return_types, mangled) ? mangled :
                    _structor_dwarf_key(mangled, dwarf_return_types)
        # A symbol no DIE describes is an alias when a described function has
        # its address, and then has that function's signature
        # (`_alias_signature_key`). Any other stays `inferred`, which both
        # generators refuse to call (`Wrapper._lacks_debug_info`).
        if dwarf_key === nothing
            twin = _alias_signature_key(mangled, get(address_of, mangled, ""), by_address, dwarf_return_types)
            twin === nothing || ((func["alias_of"], dwarf_key) = twin)
        end
        if dwarf_key !== nothing
            dwarf_info = dwarf_return_types[dwarf_key]

            # Merge return type (only the return type fields, not parameters)
            func["return_type"] = Dict(
                "c_type" => get(dwarf_info, "c_type", "void"),
                "julia_type" => get(dwarf_info, "julia_type", "Cvoid"),
                "size" => get(dwarf_info, "size", 0)
            )
            haskey(dwarf_info, "vector_size") && (func["return_type"]["vector_size"] = dwarf_info["vector_size"])
            func["return_type_source"] = "dwarf"
            
            # Merge is_vararg
            func["is_vararg"] = get(dwarf_info, "is_vararg", false)

            # Present only when a definition DIE was seen. `true` is an instance
            # method, `false` is static (no receiver). Absent → the gates keep
            # their class-table heuristic.
            if haskey(dwarf_info, "has_object_pointer")
                func["has_object_pointer"] = dwarf_info["has_object_pointer"]
            end

            # Merge parameters if available from DWARF (at function level, not in return_type)
            if haskey(dwarf_info, "parameters") && !isempty(dwarf_info["parameters"])
                func["parameters"] = dwarf_info["parameters"]
                func["parameters_source"] = "dwarf"
            else
                func["parameters_source"] = "inferred"
            end
        else
            func["return_type_source"] = "inferred"
            func["parameters_source"] = "inferred"
            func["is_vararg"] = false
        end
    end
    # Say which symbols had no DIE: the aliases that took a signature, and the
    # ones the wrapper will refuse.
    let aliases = sort!(["$(f["mangled"]) = $(f["alias_of"])" for f in functions if haskey(f, "alias_of")]),
        refused = sort!([String(f["mangled"]) for f in functions if f["return_type_source"] == "inferred"])
        isempty(aliases) || println("  metadata: ", length(aliases), " alias(es) with no debug information of their ",
                                    "own take their aliasee's signature: ", join(first(aliases, 6), ", "),
                                    length(aliases) > 6 ? ", …" : "")
        isempty(refused) || println("  metadata: ", length(refused), " exported function(s) have no debug ",
                                    "information, and the wrapper will refuse to call them: ",
                                    join(first(refused, 6), ", "), length(refused) > 6 ? ", …" : "")
    end

    # "Can an exception leave this function?" — the question the tier router asks
    # (DispatchLogic.is_ccall_safe) and the thunk generator asks (FunctionGen:
    # try_call vs call). A function counts as noexcept only when BOTH:
    #
    #   * its bare name was declared `noexcept` somewhere in the sources — the
    #     candidate set (`_scan_noexcept_functions`), and
    #   * its own mangled DEFINITION is `nounwind` in the IR the binary was linked
    #     from (`_nounwind_definitions`) — the proof.
    #
    # The proof removes every false positive of the name scan: a bare-name
    # collision, `noexcept(false)`, a throwing constructor of a class with a
    # noexcept move constructor. A definition that can unwind is never `nounwind`.
    # The candidate set keeps the routing from GROWING: `nounwind` alone would also
    # send every function the optimizer merely proved non-throwing to Tier 3, and
    # the Tier-3 emitter has type gaps the thunks tolerate (box2d `AddType`'s
    # nested enum, fmt's inferred constructor signatures). Widening is a separate
    # change, after those gaps are closed. No IR (ingest mode) means nothing is
    # noexcept, so all C++ goes to Tier 2, the router's documented safe default.
    # A function with C linkage in a C++ library is routed by the proof alone
    # (`nounwind`, which `_mark_noexcept!` records beside `is_noexcept`): ccall
    # is where those already were, so that only narrows.
    candidates = config.wrap.language == :c ? Set{String}() :
                 _scan_noexcept_functions(filter(!=(_override_unit().unit_path(config)), source_files), get_include_dirs(config))
    # The pure virtual member functions: no symbol defines one, so each gets
    # its row here, from its declaration (`_vtable_only_plan`). In front of
    # the symbols' rows, so where one Julia signature stands for a pure
    # virtual and a defined function, the defined one is still the one kept.
    # And the records such a function leaves abstract (`pure_virtuals`).
    vplan = Dict{String,Any}("bound" => Any[], "skipped" => Any[])
    # The plans below demangle every declared member's symbol one at a time:
    # the ones the in-process demangler refuses are read here in one batch
    # (`_warm_demangler!`), never one process each.
    config.wrap.language == :cpp && _warm_demangler!(record_abi)
    # The classes of `[types] templates` compiled one member at a time, and
    # the headers of those only a source file declares, for the plans below
    # and the ownership unit's.
    by_member = Set{String}()
    if config.wrap.language == :cpp
        by_member = _member_by_member_records!(config, struct_defs)
        _adopt_umbrella_headers!(config, struct_defs, record_abi)
    end
    if config.wrap.language == :cpp
        _mark_abstract_records!(record_abi, struct_defs)
        vplan = _vtable_only_plan(struct_defs, record_abi, symbols, dwarf_return_types)
        prepend!(functions, _vtable_only_function_rows(vplan, dwarf_return_types))
    end
    _apply_default_argument_identity!(functions, bound_defaults)
    _apply_heap_identity!(functions, bound_heap)
    _override_unit().identify!(functions, overrides)
    _mark_noexcept!(functions, candidates, nounwind)
    _mark_byval_params!(functions, byval)
    _mark_noreturn!(functions, linked_ir)

    # The inline constructors the library declares and does not define, for the
    # forced unit (`generate_inline_constructors`): computed from THIS binary on
    # the first extraction, and on the second carried over from the first with
    # each forced row's outcome (`emitted`: the symbol table now defines it; the
    # unit's guard declined the rest). A C bucket has none.
    plan = if inline_constructors !== nothing
        p = Dict{String,Any}(inline_constructors)
        defined = Set{String}(String(get(s, "mangled", "")) for s in symbols)
        p["forced"] = Any[(r = Dict{String,Any}(f);
                           r["emitted"] = any(in(defined), _constructor_variants(String(r["symbol"])));
                           r) for f in get(p, "forced", Any[])]
        p
    elseif config.wrap.language == :cpp
        _inline_constructor_plan(struct_defs, record_abi, symbols, config.wrap.exclude_symbols;
                                 template_headers = config.types.template_headers)
    else
        Dict{String,Any}("forced" => Any[], "skipped" => Any[])
    end
    # The same for the other inline member functions (`_inline_method_plan`):
    # `emitted` says the symbol table now defines the member.
    mplan = if inline_methods !== nothing
        p = Dict{String,Any}(inline_methods)
        defined = Set{String}(String(get(s, "mangled", "")) for s in symbols)
        p["forced"] = Any[(r = Dict{String,Any}(f); r["emitted"] = String(r["symbol"]) in defined; r)
                          for f in get(p, "forced", Any[])]
        p
    elseif config.wrap.language == :cpp
        _inline_method_plan(struct_defs, record_abi, symbols, config.wrap.exclude_symbols;
                            template_headers = config.types.template_headers, by_member = by_member)
    else
        Dict{String,Any}("forced" => Any[], "skipped" => Any[])
    end

    # The calls with default arguments left out: on the first extraction the
    # candidates the unit will try, on the second the ones it compiled, each
    # with whether its function is in the symbol table and bound.
    dargs = if default_arguments !== nothing
        bound_now = Set{String}(String(f["mangled"]) for f in functions
                                if haskey(f, "default_arguments") || haskey(f, "virtual_dispatch"))
        Dict{String,Any}("candidates" => Any[],
                         "bound" => Any[(r = Dict{String,Any}(f); r["emitted"] = String(get(r, "shim", "")) in bound_now; r)
                                        for f in get(default_arguments, "bound", Any[])],
                         "destructors" => Any[r for r in get(default_arguments, "destructors", Any[])])
    elseif config.wrap.language == :cpp
        p = _default_argument_plan(struct_defs, record_abi, symbols, config.wrap.exclude_symbols;
                                   template_headers = config.types.template_headers)
        # ...and, after them, the virtual members whose call through the
        # vtable the thunk generator cannot make (`_virtual_dispatch_plan`).
        # Asked of the generator itself, with the by-value temporaries it
        # would read (`_collect_class_raii`).
        any_virtual = any(e -> e isa AbstractDict && any(m -> m isa AbstractDict && get(m, "virtual", false) == true,
                                                          get(e, "methods", Any[])), values(record_abi))
        vplan_calls = !any_virtual ? Dict{String,Any}("candidates" => Any[]) : let G = _jlcs_ir_generator()
            raii = G._collect_class_raii(Dict{String,Any}("functions" => functions, "struct_definitions" => struct_defs,
                                                          "record_abi" => record_abi))
            _virtual_dispatch_plan(struct_defs, record_abi, functions, config.wrap.exclude_symbols;
                                   first_id = length(p["candidates"]),
                                   template_headers = config.types.template_headers,
                                   static_call = f -> try
                                       G.static_virtual_call(f, struct_defs, record_abi; class_raii = raii)
                                   catch
                                       false
                                   end)
        end
        append!(p["candidates"], vplan_calls["candidates"])
        # ...and the virtual destructors (`_virtual_destructor_plan`).
        ends = _virtual_destructor_plan(struct_defs, record_abi, functions, config.wrap.exclude_symbols;
                                        first_id = length(p["candidates"]),
                                        template_headers = config.types.template_headers)
        append!(p["candidates"], ends["candidates"])
        p["destructors"] = ends["destructors"]
        p
    else
        Dict{String,Any}("candidates" => Any[], "bound" => Any[])
    end

    # The functions that make an object with `new`: on the first extraction
    # the candidates the unit will try, on the second the ones it compiled,
    # with the classes that are plain data and each class's delete function.
    hargs = if heap_constructors !== nothing
        bound_now = Set{String}(String(f["mangled"]) for f in functions if haskey(f, "heap_constructor"))
        Dict{String,Any}("candidates" => Any[],
                         "bound" => Any[(r = Dict{String,Any}(f); r["emitted"] = String(get(r, "shim", "")) in bound_now; r)
                                        for f in get(heap_constructors, "bound", Any[])],
                         "plain" => Any[x for x in get(heap_constructors, "plain", Any[])],
                         "skipped" => Any[x for x in get(heap_constructors, "skipped", Any[])],
                         "deleters" => Dict{String,Any}(get(heap_constructors, "deleters", Dict{String,Any}())))
    elseif config.wrap.language == :cpp
        _heap_constructor_plan(struct_defs, record_abi, symbols, config.wrap.exclude_symbols;
                               template_headers = config.types.template_headers, instantiated = instantiated,
                               functions = functions)
    else
        Dict{String,Any}("candidates" => Any[], "bound" => Any[])
    end

    # Build type registry (basic types + inferred types)
    type_registry = build_type_registry(functions)

    # Gather compiler info. The C bucket emits IR with Julia's JLL clang and links
    # via in-process libLLVM — both are Base.libllvm_version (the JLL-clang ==
    # libllvm_version invariant), NOT the system llvm-config/clang. Only the
    # C++/external-fallback path uses the system toolchain. Recording system
    # llvm-config for an in-process C build is misleading — it falsely implies a
    # version skew (and once sent a debugging session chasing one), so report the
    # toolchain that actually produced the IR.
    uses_julia_llvm = config.wrap.language == :c && !config.link.fallback

    llvm_version = if uses_julia_llvm
        string(Base.libllvm_version)
    else
        try
            (out, _) = BuildBridge.execute("llvm-config", ["--version"])
            strip(out)
        catch
            "unknown"
        end
    end

    clang_version = if uses_julia_llvm
        "clang $(Base.libllvm_version) (Julia JLL)"
    else
        try
            compiler_cmd = config.wrap.language == :c ? "clang" : "clang++"
            (out, _) = BuildBridge.execute(compiler_cmd, ["--version"])
            first(split(out, '\n'))
        catch
            "unknown"
        end
    end

    # Extract STL method symbols if templates are configured
    stl_methods = Dict{String,Any}()
    if !isempty(config.types.templates)
        stl_methods = extract_stl_method_symbols(binary_path, config.types.templates;
                                                 table = _types_table(config))
        if !isempty(stl_methods)
            stl_count = sum(length(v) for v in values(stl_methods))
            println("  metadata: $(length(stl_methods)) STL containers, $stl_count methods")
        end
    end

    # A constant (a static member with a value and no storage) has nothing to
    # bind: it is named for the wrap report, never given an accessor.
    global_constants = sort!([k for (k, g) in global_vars if get(g, "constant", false) == true])
    foreach(k -> delete!(global_vars, k), global_constants)
    # A thread-local global has an instance per thread (`thread_locals`, read
    # off the linked IR) and is read through the accessor step 4c compiled
    # for it (`tls_accessor`, present in the library), or refused with the
    # reason (`tls_refused`). Metadata without the mark predates the question.
    (thread_locals === nothing || isempty(thread_locals)) ||
        _mark_thread_locals!(global_vars, thread_locals, tls_accessors, _runtime_defined_names(binary_path);
                             language = config.wrap.language)

    # The folders `discover` moved into `flags` are the project's to the wrap's
    # header walk as well.
    flag_late = _flag_late_dirs(get_compile_flags(config))
    late = vcat(late_include_dirs(config), flag_late)
    metadata = Dict{String,Any}(
        "timestamp" => string(now()),
        "project" => config.project.name,
        "binary_path" => OutputSets.published(binary_path),
        "binary_type" => string(config.binary.type),

        # Source information
        "source_files" => source_files,
        "include_dirs" => [abspath(d) for d in vcat(get_include_dirs(config), flag_late)],
        "compile_flags" => get_compile_flags(config),
        # Those searched after the system's folders, for the wrap's header walk;
        # no key where there are none, which is nearly every library.
        (isempty(late) ? () : ("late_include_dirs" => [abspath(d) for d in late],))...,

        # Symbols and functions
        "symbols" => symbols,
        "functions" => functions,
        "globals" => global_vars,  # NEW: Global variables
        "global_constants" => global_constants,
        "function_count" => length(functions),

        # Type mappings
        "type_registry" => type_registry,
        "struct_definitions" => struct_defs,  # Struct member layout from DWARF
        "record_abi" => record_abi,            # By-value records: size, pass convention, empty
        # System records the wrapper only names (`struct sockaddr_in *out`): size,
        # and the layout of those a caller has to allocate (`_pointee_records`).
        "pointee_records" => pointee_records,
        "typedef_table" => typedef_table,      # Typedef name -> Julia type resolution
        "type_typedefs" => type_typedefs,      # Typedef name -> every type it names (`_type_typedefs`)
        # Inline constructors declared in headers and defined by no translation
        # unit: the rows the forced unit defines and the ones it skipped, with
        # reasons (`_inline_constructor_plan`, `generate_inline_constructors`).
        "inline_constructors" => plan,
        # ...and the other inline member functions, the same way
        # (`_inline_method_plan`, `generate_inline_definitions`).
        "inline_methods" => mplan,
        # ...and the calls that leave default arguments out
        # (`_default_argument_plan`): `bound` rows name each function's symbol.
        "default_arguments" => dargs,
        # ...and the functions that make an object with `new`
        # (`_heap_constructor_plan`): `bound` rows name each function's
        # symbol, `plain` the classes made as Julia values, `deleters` each
        # class's `delete` (for a class with no deleting destructor).
        "heap_constructors" => hargs,
        # The pure virtual member functions: `bound` rows have a `vtable_only`
        # function row each, `skipped` rows a reason (`_vtable_only_plan`).
        "vtable_methods" => vplan,
        # Function-pointer c_types list their parameters (`function_ptr(R; P1, P2)*`).
        # Older metadata spells every one `function_ptr(R)*`, so the generators
        # build a callback's `@cfunction` example from it only when this is set.
        "function_pointer_parameters" => true,
        # A symbol with no DIE was looked up by address (`_alias_signature_key`),
        # so one still `inferred` here is no alias of a described function.
        # Older metadata never looked: the refusal says to rebuild.
        "alias_signatures" => true,

        # STL container method symbols (for JIT thunk generation)
        "stl_methods" => stl_methods,

        # What the compiler says about each type the library returns or takes
        # by value and will not copy bytewise: must it be ended, can it be
        # copied or moved, and the functions that do so (`OwnershipUnit`,
        # step 4d). Filed under this extraction's keys. Empty when no unit
        # was compiled (the extraction before step 4d, graph mode, C).
        "ownership" => ownership === nothing ? Dict{String,Any}("types" => Dict{String,Any}(), "skipped" => Any[]) :
                       _ownership_unit().metadata(ownership, struct_defs, record_abi),

        # Compiler information
        "compiler_info" => Dict(
            "llvm_version" => llvm_version,
            "clang_version" => clang_version,
            "target_triple" => _detect_target_triple(),
            "optimization_level" => config.link.optimization_level,
            "lto_enabled" => config.link.enable_lto
        ),

        # Language information
        "language" => config.wrap.language == :c ? "c" : "c++",

        # Metadata version (for future compatibility)
        "metadata_version" => "1.0"
    )
    # The classes whose virtual functions Julia can implement, and the ones
    # refused (`OverrideUnit`); no key where the library has neither.
    (overrides === nothing || (isempty(get(overrides, "classes", Any[])) && isempty(get(overrides, "skipped", Any[])))) ||
        (metadata["overrides"] = filter(((k, _),) -> k != "brought", overrides))

    return metadata
end

"""
    _structor_dwarf_key(mangled, dwarf_table) -> Union{String,Nothing}

The DWARF key for a constructor or destructor SYMBOL, or `nothing`.

The symbol table has the Itanium variants: `C1`/`C2`/`C3` (complete, base,
allocating) and `D0`/`D1`/`D2` (deleting, complete, base). clang writes the
unified `C4`/`D4` spelling into `DW_AT_linkage_name`, one DIE for every variant.
The exact-name join therefore missed EVERY constructor and destructor. Their
signatures fell back to `parse_parameters` on the demangled string, where a
by-value struct is only a name. msdfgen's `LinearSegment(Vector2, Vector2,
EdgeColor)` took `Any` arguments and stored garbage points.

Each marker position in the symbol is tried, and only a rewrite DWARF actually
has is accepted. A marker-shaped substring inside an identifier cannot produce a
real key. Exactly one hit is required. More than one is refused as ambiguous
rather than guessed.
"""
function _structor_dwarf_key(mangled::AbstractString, dwarf_table::AbstractDict)
    startswith(mangled, "_Z") || return nothing
    hits = String[]
    for m in eachmatch(r"(C[123]|D[012])(?=[EIB])", mangled)
        unified = m.match[1] == 'C' ? "C4" : "D4"
        key = mangled[1:prevind(mangled, m.offset)] * unified * mangled[m.offset+2:end]
        haskey(dwarf_table, key) && push!(hits, key)
    end
    return length(hits) == 1 ? hits[1] : nothing
end

"""
    _alias_signature_key(mangled, address, by_address, dwarf_table)
        -> Union{Nothing,Tuple{String,String}}

For a symbol no DIE describes: `(aliasee, key)`, a function at the same
`address` that `dwarf_table` describes and its key there; `nothing` when no
symbol at the address is described. `by_address` holds the library's exported
functions (`extract_symbols_from_binary`).

`int aliased_name(int) __attribute__((alias("aliased_real")))` is a second name
for `aliased_real`'s code and clang writes no DIE for it. Its signature was
then inferred from the demangled name, which for a C symbol is the name: no
parameters and `Cint`, a call that passes nothing and returns whatever the
callee computed from a stale register (2026-11-17). The code at an address is
one function's whatever it is called, so the described function's signature is
the alias's, exactly; that is the one use an address has here (a symbol's own
two names are still paired by position, `_pair_nm_outputs`). Several described
names at one address (constructor variants, identical functions a linker
folded) are the same code too, and the smallest name is taken so the answer
does not move. A constructor or destructor name is looked up as the merge
does (`_structor_dwarf_key`).

Only an exported name is a key into `dwarf_table`. A local symbol's is not:
two files may each define a `static int impl`, with different signatures, and
the table keeps one entry per name. So an alias whose aliasee is `static` (or
hidden, or a static the in-process C build promoted to `__rb_<lib>_<name>`)
finds nothing here and is refused, not given a namesake's signature. Matching
those needs the DIE's own address (`DW_AT_low_pc`), which the parser does not
read.
"""
function _alias_signature_key(mangled::AbstractString, address::AbstractString,
                              by_address::AbstractDict, dwarf_table::AbstractDict)
    for name in sort!(unique(get(by_address, address, String[])))
        name == mangled && continue
        key = haskey(dwarf_table, name) ? name : _structor_dwarf_key(name, dwarf_table)
        key === nothing || return (String(name), String(key))
    end
    return nothing
end

"""
    _mark_noexcept!(functions, candidates, nounwind)

Set `is_noexcept` on every function: `true` only when its bare `name` is a
`noexcept` candidate from the sources AND its `mangled` definition is `nounwind`
in the IR. `nounwind === nothing` (no IR, i.e. ingest) marks nothing, which sends
all C++ to Tier 2. The reasoning is in `extract_compilation_metadata`, and the
test is `test_noexcept_routing.jl`.

The proof by itself is recorded too, as `nounwind`, whenever there was IR to
read. It is what routes a function with C linkage in a C++ library
(`DispatchLogic.is_ccall_safe`): `extern "C"` changes a function's name, not
what its body may throw, and no source spelling says which of them can
(`test_c_linkage_unwind.jl`). No IR writes no key, and a reader takes a missing
key as "not proven". An alias (`alias_of`, `_alias_signature_key`) has no
definition of its own: its code is its aliasee's, so the aliasee's is the one
asked about.
"""
function _mark_noexcept!(functions, candidates::Set{String},
                         nounwind::Union{Nothing,Set{String}})
    for func in functions
        proven = nounwind !== nothing &&
                 get(func, "alias_of", get(func, "mangled", "")) in nounwind
        func["is_noexcept"] = proven && get(func, "name", "") in candidates
        nounwind === nothing || (func["nounwind"] = proven)
    end
    return functions
end

"""
    _mark_noreturn!(functions, linked_ir)

Record on every function whether it never returns to its caller, as `noreturn`
(`_noreturn_definitions` of the module(s) the library was linked from). No IR
(ingest) writes no key, which a reader takes as "not known". `[wrap] blocking`
asks: a call that never comes back must not tell Julia it left for C.
"""
function _mark_noreturn!(functions, linked_ir)
    linked_ir === nothing && return functions
    never = _noreturn_definitions(linked_ir)
    for func in functions
        func["noreturn"] = get(func, "alias_of", get(func, "mangled", "")) in never
    end
    return functions
end

"""
    _mark_byval_params!(functions, byval)

Record on every function the IR defines the `byval` parameters of its
definition, as `byval_params`: a list of `{"record", "align"}` in parameter
order (`_byval_definitions`), empty when the definition passes nothing `byval`.
A function the IR only declares, and every function when there is no IR
(`byval === nothing`: ingest), gets no key, which the generator reads as "not
recorded" and decides from DWARF alone (`_c_byval_facts`). Metadata from
before this key has the same effect, so an over-aligned record parameter is
callable only after a rebuild. An alias (`alias_of`) takes its aliasee's
definition, whose signature it has.
"""
function _mark_byval_params!(functions, byval::Union{Nothing,Dict{String,Vector{Dict{String,Any}}}})
    byval === nothing && return functions
    for func in functions
        facts = get(byval, get(func, "alias_of", get(func, "mangled", "")), nothing)
        facts === nothing || (func["byval_params"] = Any[copy(f) for f in facts])
    end
    return functions
end

"""
Parse function signatures from symbol information.
Infers parameter types and return types from demangled names.
"""
function parse_function_signatures(symbols::Vector{Dict{String,Any}},
                                   struct_names::Set{String}=Set{String}(),
                                   enum_names::Set{String}=Set{String}())::Vector{Dict{String,Any}}
    functions = Dict{String,Any}[]

    for sym in symbols
        demangled = sym["demangled"]

        # Skip vtables, typeinfo, etc.
        if startswith(demangled, "vtable") || startswith(demangled, "typeinfo")
            continue
        end

        func_info = Dict{String,Any}(
            "name" => extract_function_name(demangled),
            "mangled" => sym["mangled"],
            "demangled" => demangled,
            "return_type" => infer_return_type(demangled),
            "parameters" => parse_parameters(demangled, struct_names, enum_names),
            "is_method" => contains(_name_prefix(demangled), "::"),
            "class" => extract_class_name(demangled),
            "exported" => true
        )

        push!(functions, func_info)
    end

    return functions
end

"""
Infer return type from demangled function signature using pattern matching.
This is a fallback when DWARF debug info is unavailable for a given function.
"""
function infer_return_type(demangled::String)::Dict{String,Any}
    name = extract_function_name(demangled)
    class = extract_class_name(demangled)

    # Constructors and destructors return void
    if !isempty(class)
        bare_class = last(split(class, "::"))
        if name == bare_class || name == "~$bare_class"
            return Dict("c_type" => "void", "julia_type" => "Cvoid", "size" => 0)
        end
    end

    # Operator patterns with known return types
    if startswith(name, "operator")
        op = replace(name, "operator" => "")
        op = strip(op)
        # Boolean operators
        if op in ["==", "!=", "<", ">", "<=", ">=", "!", "&&", "||", "bool"]
            return Dict("c_type" => "bool", "julia_type" => "Bool", "size" => 1)
        end
        # Assignment/compound assignment returns reference (effectively void for FFI)
        if op in ["=", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "<<=", ">>="]
            return Dict("c_type" => "void", "julia_type" => "Cvoid", "size" => 0)
        end
        # new/new[] return pointer
        if startswith(op, "new")
            return Dict("c_type" => "void*", "julia_type" => "Ptr{Cvoid}", "size" => sizeof(Ptr))
        end
        # delete/delete[] return void
        if startswith(op, "delete")
            return Dict("c_type" => "void", "julia_type" => "Cvoid", "size" => 0)
        end
    end

    # Common naming conventions
    lower_name = lowercase(name)

    # void patterns: set_, init_, destroy_, free_, clear_, reset_, print_, write_, close_
    for prefix in ["set_", "init_", "destroy_", "free_", "clear_", "reset_",
                    "print_", "write_", "close_", "release_", "cleanup_", "remove_",
                    "delete_", "push_", "pop_", "insert_", "erase_", "swap_"]
        if startswith(lower_name, prefix)
            return Dict("c_type" => "void", "julia_type" => "Cvoid", "size" => 0)
        end
    end

    # bool patterns: is_, has_, can_, should_, contains_, empty_, valid_
    for prefix in ["is_", "has_", "can_", "should_", "contains_", "empty_", "valid_",
                    "check_", "exists_", "equals_", "matches_"]
        if startswith(lower_name, prefix)
            return Dict("c_type" => "bool", "julia_type" => "Bool", "size" => 1)
        end
    end

    # size/count patterns → size_t
    for prefix in ["size", "count", "length", "num_", "get_size", "get_count", "get_length",
                    "get_num", "capacity"]
        if startswith(lower_name, prefix)
            return Dict("c_type" => "size_t", "julia_type" => "Csize_t", "size" => sizeof(Csize_t))
        end
    end

    # Pointer-returning patterns: create_, alloc_, malloc_, new_, get_ptr, make_
    for prefix in ["create_", "alloc_", "malloc_", "new_", "make_", "open_"]
        if startswith(lower_name, prefix)
            return Dict("c_type" => "void*", "julia_type" => "Ptr{Cvoid}", "size" => sizeof(Ptr))
        end
    end

    # String-returning patterns
    for prefix in ["to_string", "get_name", "get_string", "get_path", "get_message",
                    "get_error", "strerror", "name", "what"]
        if startswith(lower_name, prefix) || lower_name == prefix
            return Dict("c_type" => "const char*", "julia_type" => "Cstring", "size" => sizeof(Ptr))
        end
    end

    # Default fallback: int (most common return type in C APIs)
    return Dict("c_type" => "int", "julia_type" => "Cint", "size" => 4)
end

"""
Find the matching `)` for the first top-level `(` in `s`, scanning at angle-bracket
depth 0 so template parameters like `std::vector<int, std::allocator<int>>` don't
cause a premature match. Returns (open_index, close_index) byte offsets, or
(0, 0) if no balanced pair exists at the top level.
"""
function _find_toplevel_paren_pair(s::AbstractString)::Tuple{Int,Int}
    open_idx = _find_toplevel_paren(String(s))
    open_idx == 0 && return (0, 0)
    angle = 0
    paren = 0
    for i in eachindex(s)
        i < open_idx && continue
        c = s[i]
        if c == '<'
            angle += 1
        elseif c == '>'
            angle -= 1
        elseif angle == 0 && c == '('
            paren += 1
        elseif angle == 0 && c == ')'
            paren -= 1
            paren == 0 && return (open_idx, i)
        end
    end
    return (0, 0)
end

"""
Split a parameter list at commas that sit at angle-bracket depth 0, so
`std::map<int, std::vector<int>>, int` splits into two parts, not four.
"""
function _split_toplevel_commas(s::AbstractString)::Vector{String}
    parts = String[]
    depth = 0
    start = firstindex(s)
    for i in eachindex(s)
        c = s[i]
        if c == '<'
            depth += 1
        elseif c == '>'
            depth -= 1
        elseif c == ',' && depth == 0
            push!(parts, String(s[start:prevind(s, i)]))
            start = nextind(s, i)
        end
    end
    if start <= lastindex(s)
        push!(parts, String(s[start:lastindex(s)]))
    end
    return parts
end

"""
Parse parameter types from demangled signature.
Example: "add(int, int)" -> [{"type": "int", "julia_type": "Cint"}, ...]
Template-aware: angle brackets in nested types do not confuse the splitter.
"""
function parse_parameters(demangled::String,
                         struct_names::Set{String}=Set{String}(),
                         enum_names::Set{String}=Set{String}())::Vector{Dict{String,Any}}
    params = Dict{String,Any}[]

    (open_idx, close_idx) = _find_toplevel_paren_pair(demangled)
    open_idx == 0 && return params

    inner = demangled[nextind(demangled, open_idx):prevind(demangled, close_idx)]
    param_types = _split_toplevel_commas(inner)

    for (i, ptype) in enumerate(param_types)
        ptype = strip(ptype)
        if isempty(ptype)
            continue
        end

        julia_type = cpp_to_julia_type(ptype, struct_names, enum_names)

        push!(params, Dict(
            "name" => "arg$i",
            "c_type" => ptype,
            "julia_type" => julia_type,
            "position" => i-1
        ))
    end

    return params
end

"""
Build type registry from functions.
Collects all unique types used in the codebase.
"""
function build_type_registry(functions::Vector{Dict{String,Any}})::Dict{String,Any}
    registry = Dict{String,Any}()

    # Add standard types
    standard_types = Dict(
        "int" => Dict("size" => 4, "alignment" => 4, "julia_type" => "Cint"),
        "float" => Dict("size" => 4, "alignment" => 4, "julia_type" => "Cfloat"),
        "double" => Dict("size" => 8, "alignment" => 8, "julia_type" => "Cdouble"),
        "char" => Dict("size" => 1, "alignment" => 1, "julia_type" => "UInt8"),
        "bool" => Dict("size" => 1, "alignment" => 1, "julia_type" => "Bool"),
        "void" => Dict("size" => 0, "alignment" => 0, "julia_type" => "Cvoid")
    )

    merge!(registry, standard_types)

    # Collect types from functions
    for func in functions
        # Add return type
        if haskey(func, "return_type")
            rt = func["return_type"]
            if haskey(rt, "c_type")
                registry[rt["c_type"]] = rt
            end
        end

        # Add parameter types
        if haskey(func, "parameters")
            for param in func["parameters"]
                if haskey(param, "c_type")
                    registry[param["c_type"]] = Dict(
                        "julia_type" => get(param, "julia_type", "Any"),
                        "inferred" => true
                    )
                end
            end
        end
    end

    return registry
end

"""
Save compilation metadata to JSON file next to binary.
This enables automatic wrapper generation!
"""
function save_compilation_metadata(config::RepliBuildConfig, source_files::Vector{String},
                                   binary_path::String;
                                   nounwind::Union{Nothing,Set{String}}=nothing,
                                   byval::Union{Nothing,Dict{String,Vector{Dict{String,Any}}}}=nothing,
                                   inline_constructors::Union{Nothing,AbstractDict}=nothing,
                                   inline_methods::Union{Nothing,AbstractDict}=nothing,
                                   default_arguments::Union{Nothing,AbstractDict}=nothing,
                                   heap_constructors::Union{Nothing,AbstractDict}=nothing,
                                   overrides::Union{Nothing,AbstractDict}=nothing,
                                   thread_locals::Union{Nothing,Set{String}}=nothing,
                                   tls_accessors::Union{Nothing,AbstractVector}=nothing,
                                   ownership::Union{Nothing,AbstractDict}=nothing,
                                   linked_ir=nothing, unit_ir=nothing)::String
    # Extract metadata
    metadata = extract_compilation_metadata(config, source_files, binary_path;
                                            nounwind=nounwind, byval=byval,
                                            inline_constructors=inline_constructors,
                                            inline_methods=inline_methods,
                                            default_arguments=default_arguments,
                                            heap_constructors=heap_constructors,
                                            overrides=overrides,
                                            thread_locals=thread_locals,
                                            tls_accessors=tls_accessors,
                                            ownership=ownership,
                                            linked_ir=linked_ir, unit_ir=unit_ir)

    # Static-promotion map (old static name → exported __rb_* symbol), written
    # by link_optimize_ir when the promotion pass ran. Slices resolve their
    # declarations through this map; tooling uses it to de-mystify nm output.
    promoted_map_path = joinpath(get_build_path(config), "promoted_symbols.json")
    if isfile(promoted_map_path)
        metadata["promoted_symbols"] = _read_json(promoted_map_path)
    end
    # Exported-alias map (public name → exported `__rb_*` alias), written only
    # when `[wrap.tier1] enable` asked for it. A slice declares the library's
    # own symbols by these names; `nm` shows each beside its aliasee.
    aliases_map_path = joinpath(get_build_path(config), "exported_aliases.json")
    if isfile(aliases_map_path)
        metadata["exported_aliases"] = _read_json(aliases_map_path)
    end

    # Save to JSON file next to binary
    output_dir = get_output_path(config)
    metadata_path = joinpath(output_dir, "compilation_metadata.json")

    open(metadata_path, "w") do io
        JSON.print(io, metadata, 2)  # Pretty print with indent=2
    end

    nfuncs = length(get(metadata, "functions", []))
    # struct_definitions also stores enums under "__enum__<name>" keys — exclude them
    # from the type count so the diagnostic matches what was actually wrapped.
    nstructs = count(k -> !startswith(k, "__enum__"),
                     keys(get(metadata, "struct_definitions", Dict())))
    println("  dwarf: $(nfuncs) functions, $(nstructs) types")
    return metadata_path
end
