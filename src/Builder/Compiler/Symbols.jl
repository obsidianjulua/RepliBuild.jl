# Compiler/Symbols.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# Symbol tables: what a binary defines and exports (`nm`, the dynamic table,
# the PE export directory), `extract_symbols_from_binary` and its screens,
# `verify_wrap_surface`, and what a built library's own handle resolves.

"""
    verify_wrap_surface(config, binary_path, metadata_path)

Guard: every function the wrapper is about to emit must be resolvable in the built
library's **dynamic** symbol table, under the exact symbol name the wrapper will
`ccall`.

**The wrap surface and the runtime surface come from two different symbol tables and
nothing has ever checked that they agree.** `extract_compilation_metadata` correlates
DWARF against `extract_symbols_from_binary`, which reads `nm -g` — the full `.symtab`.
The generated wrapper resolves through `dlsym`, which sees only `.dynsym`
(`extract_symbols_nm` uses `nm -D` for exactly this reason). A symbol present in one
and absent from the other is wrapped, documented, exported — and fails at the first
call. Today the two agree everywhere; the check is cheap and the disagreement is
silent, which is the whole argument for asserting it.

**`promote_statics` is what makes them disagree.** It treats hidden visibility as
"internal" (`_promote_statics_libllvm`: `needs_promotion` tests linkage OR
hidden/protected visibility) and renames such definitions to `__rb_<lib>_<name>`,
which by design drops them from the wrap surface — DWARF still names the original, so
the renamed symbol has no DWARF match. That is correct while `hidden` means what the
library's author meant by it.

Compile with `-fvisibility=hidden` and it stops meaning that. Every function the
library did not annotate `visibility("default")` goes hidden — **including public API
whose export macro is a bare `extern`**, which is lua's `LUA_API` and is common. Then
promotion renames the entire API to `__rb_*` and the wrapper generates nothing, from a
build that succeeded and warned about nothing. Reproduced 2026-09-15 on a library-free
three-function fixture through the JLL clang: `annotated_public` (carrying
`__attribute__((visibility("default")))`) survives under its own name; `bare_extern_public`
and `uses_helper` both come back as `__rb_fix_*`. The first of those is API.

`test_cache_invalidation.jl` records the same interaction from the other side —
"`internal_helper` under that flag is external-linkage-and-hidden (the LUAI_FUNC
shape), so static promotion re-exports it as `__rb_cachetest_internal_helper` … assert
names, never export counts, on anything downstream of promotion." **This guard asserts
names.** The one count it reads is the degenerate zero.

Two rules, neither carrying a threshold:

  * **R1 — collapse.** The wrap surface is empty while promotion renamed symbols. That
    is the failure above, observed rather than inferred: something was compiled, and
    all of it left under a different name. A graph library's exported globals
    count as a surface (`_exported_globals`); a single library's do not.
  * **R2 — reachability.** Every wrappable function appears in the dynamic table under
    its `mangled` name. Measured across all 31 built Hub packages 2026-09-15 —
    **0 offenders**, including every C++ package (constructor clones and weak template
    instantiations are all present in `.dynsym`), so a non-empty offender list is news
    rather than noise.

Runs BEFORE `save_project_hash`: a build that fails this must not leave a cache marker
claiming it succeeded, or the next run skips straight past the failure.
"""
function verify_wrap_surface(config::RepliBuildConfig, binary_path::String,
                             metadata_path::Union{Nothing,String})
    config.binary.type == :executable && return
    (isnothing(metadata_path) && return); isfile(metadata_path) || return
    isfile(binary_path) || return

    metadata = try
        _read_json(metadata_path)
    catch e
        @debug "wrap-surface guard: metadata unreadable" exception=e
        return
    end
    functions = get(metadata, "functions", nothing)
    functions isa Vector || return

    # `dlsym` sees the dynamic table on ELF; a PE has none, and the export directory
    # is the equivalent authority there.
    reachable = _runtime_symbol_names(binary_path)
    reachable === nothing && return   # cannot ask the question ⇒ assert nothing
    isempty(reachable) && return

    promoted_count = count(startswith(s, "__rb_") for s in reachable)

    # R1 — the degenerate case, and the only place a count is read.
    #
    # This used to require `promoted_count > 0`, on the theory that promotion was
    # how a surface collapsed. That made the check VACUOUS for the commoner
    # shape: `-fvisibility=hidden` with `promote_statics` OFF hides the API
    # without renaming anything, so `promoted_count` is 0, `functions` is empty,
    # and R2 below — which only inspects functions that exist — asserts nothing
    # about an empty vector. llamacpp went through here with its entire API
    # hidden (GGML_API is a bare `extern` unless GGML_SHARED is defined), linked
    # 101 MB, wrapped zero functions, and exited 0.
    #
    # So the trigger is the empty surface itself. Promotion only selects which
    # advice to give.
    #
    # A templates-only package (`[types] templates` and no source of its own:
    # test_stl_extract's -O2 ctor probe) has no `functions`: its whole surface
    # is the STL method table, which the C++ generator binds as container
    # factories. Its own helpers (`replibuild_force::ref`/`tag`) are filtered
    # out of `functions` since 2026-11-13, so the table is what stands for the
    # surface there, and an empty table is the empty surface again.
    stl_table = get(metadata, "stl_methods", nothing)
    stl_bound = stl_table isa Dict && any(v -> v isa Vector && !isempty(v), values(stl_table))
    # A graph library's surface may be its exported globals alone (Abseil's
    # `log_internal_nullguard`: three constants, no function), which the
    # project's other libraries link and its wrapper reads through accessors
    # (`GraphMode.no_surface` counts them too). A single library keeps the
    # rule as it was: there an empty function list is what `-fvisibility=hidden`
    # leaves of an API, and a global that stayed exported proves nothing.
    graph_data = config.graph === nothing ? String[] : _exported_globals(metadata, reachable)
    # A pure virtual's row (`_is_vtable_only`) names no symbol of the library.
    # It does not make a surface (a library whose whole API is hidden must not
    # pass on its interfaces' declarations alone), and R2 has no name to find.
    if all(_is_vtable_only, functions) && !stl_bound && isempty(graph_data)
        cause = promoted_count > 0 ? """
        $(promoted_count) of those symbols are `__rb_*` promoted internals, so the
        API was RENAMED away: `-fvisibility=hidden` made every unannotated function
        hidden, and `[link] promote_statics` reads hidden as internal. lua's
        `LUA_API` is the type case.

        Fix in the package replibuild.toml:
          • drop `-fvisibility=hidden` from [compile] flags, or
          • set `[link] promote_statics = false` to stop the renaming (this also
            disables Tier-1 slicing, which is off by default anyway), or
          • if upstream really does annotate its exports, check that the annotation
            reached this TU — a missing -D can turn FOO_API into a bare `extern`.""" : """
        Nothing was renamed — the API is simply not in the dynamic table. With
        `-fvisibility=hidden` in [compile] flags, that means upstream's export
        macro is INERT in this build. Annotations like GGML_API / LLAMA_API /
        LUA_API expand to `__attribute__((visibility("default")))` only inside an
        `#ifdef` on a matching *_SHARED define; undefined, they are a bare
        `extern` and the flag hides them.

        Confirm which you have before changing anything — the annotation being
        present in the header proves nothing:
          echo '#include "<public header>"' | clang++ -E -x c++ <your -D flags> -I<inc> - | grep '<a known function>'
        A live annotation shows __attribute__((visibility("default"))) on that
        line; an inert one shows the bare declaration.

        Fix in the package replibuild.toml:
          • add the defines that activate the macro (e.g. -DGGML_SHARED,
            -DLLAMA_SHARED), or
          • drop `-fvisibility=hidden` from [compile] flags.

        If you reached for the flag to keep generated or vendored symbols OUT of
        the wrapper, `[wrap] exclude_symbols` does that directly and without
        touching visibility."""

        error("""
        RepliBuild: the wrappable surface of $(basename(binary_path)) is EMPTY.

        The library built and exports $(length(reachable)) dynamic symbols, but NOT
        ONE function survived with a name DWARF can match. The wrapper would be
        generated with no functions at all, and would fail at the first call site
        with UndefVarError rather than here.

        $cause
        """)
    end

    # R2 — names, never counts.
    offenders = String[]
    for f in functions
        f isa Dict || continue
        _is_vtable_only(f) && continue
        sym = get(f, "mangled", "")
        isempty(sym) && (sym = get(f, "name", ""))
        isempty(sym) && continue
        sym in reachable || push!(offenders, sym)
    end
    isempty(offenders) && return

    shown = first(offenders, 12)
    more  = length(offenders) - length(shown)
    error("""
    RepliBuild: $(length(offenders)) wrappable function(s) are NOT reachable in
    $(basename(binary_path)).

    These names were correlated against DWARF and would be emitted as `ccall` targets,
    but `dlsym` cannot resolve them — they are in the full symbol table and absent from
    the dynamic one. Every call would fail at runtime with an unresolved symbol, and
    the wrapper gives no sign of it at generation time.

    $(join(["    → " * o for o in shown], "\n"))$(more > 0 ? "\n    … and $more more" : "")

    The usual cause is hidden visibility reaching functions that are public API — see
    the `-fvisibility=hidden` × `promote_statics` interaction in this function's
    docstring. Check in the package replibuild.toml:
      • [compile] flags for `-fvisibility=hidden` or a `-D` that turns upstream's
        export macro into a bare `extern`;
      • [link] promote_statics, which renames hidden definitions to `__rb_*`.
    """)
end

"""
    _exported_globals(metadata, reachable) -> Vector{String}

The symbols of the metadata's `globals` the dynamic table `reachable` has,
sorted: a global is keyed by the symbol the loader binds, or names it under
`symbol` (`_library_variables`). What `verify_wrap_surface` counts as a
graph library's surface beside its functions.
"""
function _exported_globals(metadata::AbstractDict, reachable)::Vector{String}
    globals = get(metadata, "globals", nothing)
    globals isa AbstractDict || return String[]
    out = String[]
    for (key, entry) in globals
        sym = entry isa AbstractDict ? get(entry, "symbol", key) : key
        sym isa AbstractString || (sym = key)
        String(sym) in reachable && push!(out, String(sym))
    end
    return sort!(out)
end

# =============================================================================
# WHAT A PE BINARY ACTUALLY EXPORTS
# -----------------------------------------------------------------------------
# `nm -g --defined-only` is not a library's API on Windows, and the gap is not
# cosmetic.
#
# mingw links its C runtime, startup code and unwinder STATICALLY into every
# DLL. Those objects carry defined global symbols, so nm reports them exactly
# like the library's own functions: snprintf, memcpy, atexit, fprintf, abort,
# _CRT_INIT, operator new. On ELF the same code lives in a shared libc and is
# only ever REFERENCED, so nm's answer and the library's API are the same list
# and nothing had to distinguish them.
#
# The consequence is not a longer list, it is a broken build. `snprintf` was
# recorded as an exported function of test/c_test, RepliBuild generated a thunk
# for it, and the JIT then had to resolve `snprintf` at materialisation. It
# cannot: the symbol is in the COFF symbol table but NOT in the DLL's export
# directory, so GetProcAddress — and therefore dlsym, and therefore ORC's
# process search — does not find it. The session died with
#
#     JIT session error: Symbols not found: [ snprintf ]
#
# and the run then hung rather than failing.
#
# PE answers the question exactly, in the export directory, which is also the
# only thing GetProcAddress will ever consult — so it is the right authority in
# the strongest sense: a symbol outside it cannot be called through the library
# even in principle. Measured across the fixtures: c_test 115 nm symbols / 28
# exports, mi_test 133/43, vi_test 142/56, stl_test 691/513, and zero CRT
# symbols in any export table.
#
# ELF's equivalent is the dynamic symbol table, which is what `nm -D` reads —
# and `nm -D` is an error on PE ("File format has no dynamic symbol table"),
# which is why the sites that used it never worked on Windows.
# =============================================================================

"""
    _nm_dynamic_names(nm_output) -> Set{String}

The names in `nm -D --defined-only` output (mangled, never `--demangle`), with any
ELF symbol-version suffix cut. GNU nm prints a versioned definition as
`deflate@@ZLIB_1.2.0` (or `name@VER` for a non-default version), but the loader
binds, and DWARF names, `deflate`. Left on, every symbol of a library built with
a version script looked absent. A mangled name never contains `@`, so cutting at
the first one is exact; demangled output can (`basic_format_arg@fmt`), which is
why this takes mangled output only.
"""
function _nm_dynamic_names(nm_output::AbstractString)
    names = Set{String}()
    for line in eachsplit(nm_output, '\n')
        parts = split(strip(line))
        length(parts) >= 3 || continue
        push!(names, String(first(split(parts[3], '@'))))
    end
    return names
end

"""
    _pe_crt_dll(binary_path) -> Union{Nothing,String}

The C runtime a PE binary allocates from, as the DLL to resolve `free` in:
`"ucrtbase.dll"` when it imports the UCRT (`api-ms-win-crt-*`, which every
CLANG64-built library does), `"msvcrt.dll"` when it imports that, `nothing` off
Windows or when the import table cannot be read.

Julia itself is linked against msvcrt.dll, so `Libc.free` on memory such a library
malloc'd frees into the wrong heap and the process dies with
STATUS_HEAP_CORRUPTION. Generated wrappers free through this DLL instead
(`libc_free`).
"""
function _pe_crt_dll(binary_path::String)
    Sys.iswindows() || return nothing
    out = try
        readchomp(pipeline(ignorestatus(Tools.tool_cmd(`$(_gnu_objdump()) -p $binary_path`)), stderr = devnull))
    catch
        return nothing
    end
    imports = Set(lowercase(m.captures[1]) for m in eachmatch(r"DLL Name:\s*(\S+)", out))
    any(d -> startswith(d, "api-ms-win-crt-") || d == "ucrtbase.dll", imports) && return "ucrtbase.dll"
    "msvcrt.dll" in imports && return "msvcrt.dll"
    return nothing
end

"""
    _runtime_defined_names(library_path) -> Union{Set{String},Nothing}

Every symbol the loader can actually resolve in `library_path`, or `nothing`
when that cannot be determined. PE's export directory answers this on Windows;
`nm -D` reads ELF's dynamic symbol table elsewhere, and is a hard ERROR rather
than an empty answer on PE — hence the split.

`nothing` and an empty set mean different things and callers must not conflate
them: `nothing` is "could not look", which has to fail safe, while an empty set
is a real answer about a library that exports nothing.

Here in the Builder because `parse_dwarf_dump` asks it too: a toolchain record
keeps its layout only for what an exported function or global crosses by value.
"""
function _runtime_defined_names(library_path::AbstractString)
    isfile(library_path) || return nothing
    pe = _pe_exported_names(library_path)
    pe === nothing || return pe
    (out, code) = try
        BuildBridge.execute("nm", ["-D", "--defined-only", library_path])
    catch
        return nothing
    end
    code == 0 || return nothing
    return _nm_dynamic_names(out)
end

"""
    _excluded_spellings(mangled, demangled) -> Vector{String}

Every spelling a forced row's exclusion was matched on (`_without_excluded_symbols`:
the mangled names, the function's own signature (`_own_signature`: no return
type) and its function name), written on the
plan's skipped row as `excluded`. Wrap reads them (`Wrapper._apply_symbol_filter!`):
a member the build left out for a pattern is in neither the library nor the
metadata, and the pattern that dropped it still matched something.
"""
_excluded_spellings(mangled, demangled::AbstractString) =
    unique!(vcat(String[String(m) for m in mangled], String[_own_signature(demangled), extract_function_name(String(demangled))]))

"""
    _without_excluded_symbols(exported, symbols, patterns) -> AbstractSet{String}

`exported` less every symbol that `[wrap] exclude_symbols` drops, matched the
way wrap matches it (`Wrapper._apply_symbol_filter!`). A function, from
`symbols`, on its mangled spelling, its own signature (`_own_signature`: the
demangled spelling without the return type a template instance carries), or
its function name (`extract_function_name`, which `parse_function_signatures`
records as `name`). A global on the exported name itself: `symbols` holds code symbols
only (`extract_symbols_from_binary`), and an unmangled global's symbol is its
name, which is what wrap matches a global on.

What wrap will not bind seeds no toolchain record. glfw is built without
`-fvisibility=hidden`, so its internal state global `_glfw` is exported, and
its TOML drops `_glfw*`; the by-value walk from that global still kept glibc's
`pthread_mutex_t`, `__pthread_mutex_s` and `re_pattern_buffer` and the
kernel's `input_absinfo`, and Glfw.jl grew them and the `_GLFW*` records that
hold them (2026-11-08). `patterns` empty returns `exported` itself.
"""
function _without_excluded_symbols(exported::AbstractSet{String}, symbols, patterns::Vector{String})
    isempty(patterns) && return exported
    (matches, _) = _glob_matcher(patterns)
    dropped = Set{String}()
    for s in symbols
        mangled = get(s, "mangled", nothing)
        demangled = get(s, "demangled", nothing)
        mangled isa AbstractString || continue
        if matches(mangled) ||
           (demangled isa AbstractString && (matches(_own_signature(demangled)) || matches(extract_function_name(String(demangled)))))
            push!(dropped, String(mangled))
        end
    end
    for name in exported                      # globals: data symbols are not in `symbols`
        matches(name) && push!(dropped, name)
    end
    return isempty(dropped) ? exported : setdiff(exported, dropped)
end

"""
    _pe_exported_names(binary_path) -> Union{Nothing,Set{String}}

The names in a PE binary's export directory, or `nothing` when the question
cannot be answered — not Windows, no GNU objdump, or a binary with no export
table at all.

`nothing` means "do not filter", so a missing tool degrades to the old
behaviour rather than silently emptying a library's API.
"""
function _pe_exported_names(binary_path::String)
    Sys.iswindows() || return nothing
    dumper = _dwarf_dumper()
    dumper === nothing && return nothing

    out = try
        readchomp(pipeline(ignorestatus(Tools.tool_cmd(`$(dumper.tool) -p $binary_path`)), stderr = devnull))
    catch
        return nothing
    end

    names = Set{String}()
    started = false
    for line in split(out, '\n')
        if !started
            occursin("[Ordinal/Name Pointer] Table", line) && (started = true)
            continue
        end
        # Rows are `[   0] +base[   1]  0000 aabb_area`; older binutils drop the
        # +base/hint columns. Taking the last field covers both.
        m = match(r"^\s*\[\s*\d+\]\s+(.*\S)\s*$", line)
        if m === nothing
            # objdump prints an `Ordinal Hint Name` header under the marker
            # before the first row, so a non-row line only ends the table once
            # rows have started. Breaking on the header instead made the answer
            # always empty, which reads as "could not ask" and silently
            # restores the unfiltered behaviour this exists to replace.
            isempty(names) && continue
            break
        end
        push!(names, String(last(split(m.captures[1]))))
    end

    return isempty(names) ? nothing : names
end

"""
    _runtime_symbol_names(binary_path) -> Union{Nothing,Set{String}}

The names a loader can bind in `binary_path`: the PE export directory on Windows,
the dynamic symbol table (`nm -D`) elsewhere. `nothing` when neither could be
read, which callers treat as "do not filter".

This is the set a thunk's target has to be in. `nm -g` is not: on PE it reads the
COFF symbol table, where a function the DLL does not export is still a global `T`.
"""
function _runtime_symbol_names(binary_path::String)
    pe = _pe_exported_names(binary_path)
    pe === nothing || return pe
    (out, rc) = BuildBridge.execute("nm", ["-D", "--defined-only", binary_path])
    rc == 0 || return nothing
    return _nm_dynamic_names(out)
end

"""
    _nm_code_lines(output) -> Vector{NTuple{3,String}}

The `(address, type, name)` of every code symbol in an `nm` listing: types
`T` (text) and `W` (weak), which cover C++ template instantiations and inline
functions whose definitions live in headers, and the local-linkage `t`/`w`
nm reports for static functions, so a static C function exported through
`-fvisibility=default` still surfaces. The name is everything after the type,
so a demangled name keeps its spaces.
"""
function _nm_code_lines(output::AbstractString)::Vector{NTuple{3,String}}
    out = NTuple{3,String}[]
    for line in split(output, '\n')
        line = strip(line)
        isempty(line) && continue
        parts = split(line)
        length(parts) >= 3 || continue
        String(parts[2]) in ("T", "W", "t", "w") || continue
        push!(out, (String(parts[1]), String(parts[2]), join(parts[3:end], " ")))
    end
    return out
end

"""
    _pair_nm_outputs(mangled_output, demangled_output) -> Vector{NTuple{4,String}}

Every code symbol as `(address, type, mangled, demangled)`, from the two
listings `nm -gp --defined-only` (mangled) and `nm -gpC --defined-only`
(demangled) of one binary. With `-p` (no sort) both print the symbol table in
its own order, so line *i* of one is line *i* of the other, and each symbol
keeps its own two names.

Pairing by ADDRESS, as this did until 2026-11-13, gave every symbol at an
address the mangled name of whichever symbol nm listed last there. Clang
emits constructors and destructors as aliases (`-mconstructor-aliases`): D1
is D2's alias always, and at `-O1` and above a derived class's trivial
destructor is an alias of its base's, so tinyxml2's `~XMLComment`,
`~XMLUnknown`, `~XMLDeclaration` and `~XMLNode` D1/D2 were eight names at one
address. The metadata then carried `XMLNode`'s D2 symbol four times, once per
class, demangled as each derived destructor and with each derived class as
its `class`, and the derived classes' own symbols not at all:
`XMLComment_destroy_XMLComment` called `_ZN8tinyxml27XMLNodeD2Ev` under
`this::Ptr{XMLNode}`. The address map stays as the fallback for an `nm` whose
two listings do not line up (a count or an address differs), with a warning;
there, as before, a `__rb_` alias (`_alias_exports!`, Tier 1) never displaces
the real name at its address and any other name may.
"""
function _pair_nm_outputs(mangled_output::AbstractString, demangled_output::AbstractString)
    mangled = _nm_code_lines(mangled_output)
    demangled = _nm_code_lines(demangled_output)
    aligned = length(mangled) == length(demangled) &&
              all(i -> mangled[i][1] == demangled[i][1] && mangled[i][2] == demangled[i][2],
                  eachindex(mangled))
    if aligned
        return [(d[1], d[2], m[3], d[3]) for (m, d) in zip(mangled, demangled)]
    end
    @warn "nm's mangled and demangled listings do not line up ($(length(mangled)) and " *
          "$(length(demangled)) code symbols); pairing them by address, where aliased " *
          "symbols (constructors, destructors) share one name"
    address_to_mangled = Dict{String,String}()
    for (address, _, name) in mangled
        prev = get(address_to_mangled, address, nothing)
        if prev === nothing || !startswith(name, "__rb_") || startswith(prev, "__rb_")
            address_to_mangled[address] = name
        end
    end
    return [(address, typ, get(address_to_mangled, address, name), name) for (address, typ, name) in demangled]
end

"""
    _order_like_listing(pairs, sorted_output) -> Vector{NTuple{4,String}}

`pairs` (`_pair_nm_outputs`) in the order of `sorted_output`, nm's own sorted
demangled listing (`nm -gC --defined-only`, no `-p`): the order the metadata's
`functions` have always had, which every emitted wrapper follows, and which
nm collates by the locale (`en_US.UTF-8` folds case and skips punctuation),
so nothing here reproduces it. Each sorted line takes the next pair with its
address, type and demangled name; among aliases of one demangled name (D1 and
D2, C1 and C2 at one address) the smaller mangled name comes first, which is
the order the address map gave them. It only places them: which variant a
wrapper binds is decided by the variant (GeneratorCpp's `_structor_bindings`),
no longer by `_dedup_method_chunks` keeping the last one, which was D2 and C2.
A pair no sorted line claims is appended, sorted the same way, with a warning.
"""
function _order_like_listing(pairs::AbstractVector{NTuple{4,String}}, sorted_output::AbstractString)
    queues = Dict{NTuple{3,String},Vector{NTuple{4,String}}}()
    for p in pairs
        push!(get!(() -> NTuple{4,String}[], queues, (p[1], p[2], p[4])), p)
    end
    for q in values(queues)
        sort!(q; by = p -> p[3])
    end
    out = NTuple{4,String}[]
    for key in _nm_code_lines(sorted_output)
        q = get(queues, key, nothing)
        (q === nothing || isempty(q)) && continue
        push!(out, popfirst!(q))
    end
    left = sort!([p for q in values(queues) for p in q]; by = p -> (p[4], p[3]))
    isempty(left) || @warn "$(length(left)) code symbol(s) of nm's unsorted listing are not in its sorted one; appended"
    append!(out, left)
    return out
end

"""
    extract_symbols_from_binary(binary_path; api = Set{String}()) -> Vector{Dict}

Extract symbol information from compiled binary using nm.
Returns vector of symbol dictionaries with mangled/demangled names.

`api` names symbols that are the library's API whatever namespace they are
in: the functions a recipe's `[types] instantiate` names (`_instantiated_symbols`),
which the standard-library screen (`_is_stdlib_internal`) would otherwise
drop (`std::make_shared<T, A...>`, a member of a library's own
`std::numeric_limits<T>` specialization). Every other screen still applies.
"""
function extract_symbols_from_binary(binary_path::String; api::AbstractSet{String} = Set{String}())
    # Two listings in the symbol table's own order (`-p`), so they pair line
    # by line (`_pair_nm_outputs`), and the sorted demangled listing for the
    # order (`_order_like_listing`): nm's default sort collates the demangled
    # names when `-C` is given and the mangled ones otherwise, and the
    # metadata's order is the wrapper's.
    (mangled_output, exitcode1) = BuildBridge.execute("nm", ["-gp", "--defined-only", binary_path])
    if exitcode1 != 0
        @warn "nm command failed: $mangled_output"
        return Dict{String,Any}[]
    end

    (demangled_output, exitcode2) = BuildBridge.execute("nm", ["-gpC", "--defined-only", binary_path])
    if exitcode2 != 0
        @warn "nm demangled command failed: $demangled_output"
        return Dict{String,Any}[]
    end

    (sorted_output, exitcode3) = BuildBridge.execute("nm", ["-gC", "--defined-only", binary_path])
    if exitcode3 != 0
        @warn "nm sorted command failed: $sorted_output"
        return Dict{String,Any}[]
    end

    # On PE, nm's answer includes the statically-linked C runtime and is not
    # this library's API — see _pe_exported_names for what that cost. `nothing`
    # means the question could not be asked, and then nothing is screened out.
    exported = _pe_exported_names(binary_path)

    # Build symbols array with both mangled and demangled
    symbols = Dict{String,Any}[]
    paired = _demangle_unread(_order_like_listing(_pair_nm_outputs(mangled_output, demangled_output), sorted_output))
    for (address, symbol_type, mangled_name, demangled_name) in paired
        # Filter out libstdc++/libc++ internals that get inlined into the
        # binary as weak symbols. These come from #include <vector> et al.
        # — they're "defined-only" because the inliner emitted them, not
        # because the user wrote them. Wrapping them produces signatures
        # referencing types we never declared (e.g. `std::less<void>`).
        # Deliberate STL container wrapping goes through extract_stl_method_symbols
        # under [types].templates, not this general path.
        # A function the recipe names in `[types] instantiate` is its own
        # line, and API whatever namespace it is in.
        if _stdlib_screened(mangled_name, demangled_name, api)
            continue
        end

        # Not in the PE export directory ⇒ not API, whatever nm says.
        # This is the screen that keeps mingw's statically-linked CRT
        # out: snprintf and friends are defined globals in the COFF
        # symbol table and absent from the export directory, so nothing
        # can reach them through the library — GetProcAddress consults
        # only that directory. Wrapping one produced a thunk the JIT
        # could not resolve, and the failure hung the run.
        if exported !== nothing && !(mangled_name in exported)
            continue
        end

        # Promoted statics (`__rb_<lib>_*`, static-promotion pass) are
        # slice-binding surface, not API: they carry no matching DWARF
        # entry under the promoted name, so wrapping them would emit
        # zero-arg garbage. The wrapper never sees them; slices bind by
        # symbol at JIT time.
        if startswith(mangled_name, "__rb_") || startswith(demangled_name, "__rb_")
            continue
        end

        # The templates TU's own helpers (`replibuild_force::ref<T>`,
        # `replibuild_force::tag<T, N>`; `_TEMPLATE_FORCE_PREAMBLE`,
        # `_write_template_tu`) are never API: `ref` returns a
        # reference to address 1 and exists to be named, `tag` to be
        # read off the symbol table. They were wrapped as functions
        # (clipper2's wrapper carried five) until 2026-11-13.
        # Asked of the mangled name too: a demangler older than the compiler
        # leaves a name it cannot read as it is (a pack of non-type template
        # parameters, `TpTn`), and one such helper was wrapped as a function.
        if occursin("replibuild_force::", demangled_name) || occursin("16replibuild_force", mangled_name)
            continue
        end

        # Itanium adjustor thunks are vtable-slot entry points, not API:
        # they fix up `this` on entry (a fixed subtraction, or a vcall
        # offset read through the vptr) and tail-jump to the real method.
        # Nothing should reach one BY NAME — an override is reached
        # through the vtable (the vcall producer) or after an explicit
        # upcast (`Derived_as_Base2`).
        #
        # Same reasoning as `__rb_*` above, and the same failure: no
        # DWARF subprogram describes a thunk, so `parse_function_signatures`
        # infers the signature from the demangled string — where the
        # "class" is the demangler's PHRASE ("non-virtual thunk to
        # Derived"), not a class name. No aggregate is named that, so
        # neither receiver gate (`FunctionGen._has_receiver`,
        # `GeneratorCpp`'s `struct_types` check) synthesizes `this`, and
        # the wrapper emits a zero-argument function calling a method that
        # needs `this` in rdi. Proven live 2026-08-13, not latent:
        # `ViTest.virtual_thunk_to_Diamond_tag()` was exported and
        # SIGSEGV'd — the virtual-thunk form dereferences the garbage
        # `this` twice (`mov (%rdi),%rax; mov -0x20(%rax),%rax`) to read
        # the vcall offset out of the vptr.
        if _is_itanium_thunk(mangled_name, demangled_name)
            continue
        end

        # A thread-local global's accessor (`_tls_accessor_name`) is read
        # through the global, never offered as a function of its own; and C++'s
        # own helpers for a thread-local variable (`_ZTH`, "TLS init function
        # for x", and `_ZTW`, "TLS wrapper function for x") exist for the
        # compiler to call, the first one exported by every unit that
        # initializes such a variable dynamically. Wrapped, it was a refusal
        # stub named `_ZTH3dyn`.
        if startswith(mangled_name, "replibuild_tls_") || _is_tls_helper(mangled_name, demangled_name)
            continue
        end

        # The functions that end, copy and move an object of a type the
        # library returns by value (`OwnershipUnit`): a wrapper calls them for
        # the object it holds, and never offers them as functions.
        startswith(mangled_name, "replibuild_own_") && continue
        # ...nor the ones that end an object whose virtual functions are Julia's.
        # or that give one to a smart pointer.
        (startswith(mangled_name, "replibuild_over_end_") || startswith(mangled_name, "replibuild_over_smart_")) && continue

        push!(symbols, Dict(
            "mangled" => mangled_name,
            "demangled" => demangled_name,
            "type" => symbol_type,
            "address" => address
        ))
    end

    return symbols
end

"""
    _is_itanium_thunk(mangled, demangled) -> Bool

Return true for Itanium ABI thunk symbols — `_ZTh` (non-virtual / this-adjusting),
`_ZTv` (virtual), `_ZTc` (covariant return).

These belong to the mangling grammar's `<special-name>` production, so a `_ZT`
prefix can never collide with an ordinary function; the remaining `_ZT*` special
names (`_ZTV` vtable, `_ZTI`/`_ZTS` typeinfo, `_ZTT` VTT, `_ZTC` construction
vtable) are **data** symbols and never reach this filter — the caller admits only
nm types `T`/`W`/`t`/`w`. Verified against the MI and VI fixtures: every `_ZT*`
symbol with a code type is a thunk, and every vtable/typeinfo one is `D`/`R`/`V`.

The demangled phrases are checked as well because the caller falls back to the
demangled string when the address→mangled lookup misses, and because an ingested
binary may be stripped of the mangled form.
"""
function _is_itanium_thunk(mangled::AbstractString, demangled::AbstractString)::Bool
    startswith(mangled, "_ZTh") && return true    # non-virtual thunk to X
    startswith(mangled, "_ZTv") && return true    # virtual thunk to X
    startswith(mangled, "_ZTc") && return true    # covariant return thunk to X
    startswith(demangled, "non-virtual thunk to ") && return true
    startswith(demangled, "virtual thunk to ") && return true
    startswith(demangled, "covariant return thunk to ") && return true
    return false
end

"""
    _is_tls_helper(mangled, demangled) -> Bool

C++'s functions for a thread-local variable: `_ZTH<x>`, which initializes it
in the calling thread, and `_ZTW<x>`, which returns its address after that.
Both `<special-name>`s of the Itanium grammar (no ordinary function's name
begins `_ZT`), the compiler's to call.
"""
function _is_tls_helper(mangled::AbstractString, demangled::AbstractString)::Bool
    (startswith(mangled, "_ZTH") || startswith(mangled, "_ZTW")) && return true
    return startswith(demangled, "TLS init function for ") || startswith(demangled, "TLS wrapper function for ")
end

"""
    _is_stdlib_internal(mangled, demangled) -> Bool

Return true for symbols that live in the C++ standard library's namespaces
(`std`, `__gnu_cxx`, `__cxxabiv1`). These are inlined-into-the-binary as weak
symbols but are not part of the user's API.

The Itanium ABI mangled name is the precise signal: anything starting with
`_ZSt`, `_ZNSt`, `_ZNKSt`, `_ZNVSt`, `_ZNKVSt` is in the std namespace;
`_ZN9__gnu_cxx`/`_ZN10__cxxabiv1` cover libstdc++ extensions and the C++ ABI
runtime. The demangled name is the fallback for symbols whose mangled name
didn't survive (e.g. plain C exports, vtable/typeinfo strings).
"""
function _is_stdlib_internal(mangled::AbstractString, demangled::AbstractString)::Bool
    # Itanium ABI prefix checks — these are structural, not heuristic
    startswith(mangled, "_ZSt") && return true       # std::foo
    startswith(mangled, "_ZNSt") && return true      # nested std::Bar::foo
    startswith(mangled, "_ZNKSt") && return true     # const member in std
    startswith(mangled, "_ZNVSt") && return true     # volatile member in std
    startswith(mangled, "_ZNKVSt") && return true    # const volatile member in std
    # `_ZZ` prefix marks symbols defined inside another function's body
    # (e.g. nested helper types in libstdc++ inline templates). When the
    # enclosing function lives in std, treat the inner symbol as stdlib too.
    startswith(mangled, "_ZZSt") && return true
    startswith(mangled, "_ZZNSt") && return true
    startswith(mangled, "_ZZNKSt") && return true
    startswith(mangled, "_ZZNVSt") && return true
    startswith(mangled, "_ZN9__gnu_cxx") && return true
    startswith(mangled, "_ZNK9__gnu_cxx") && return true
    startswith(mangled, "_ZZN9__gnu_cxx") && return true
    startswith(mangled, "_ZN10__cxxabiv1") && return true
    startswith(mangled, "_ZNK10__cxxabiv1") && return true
    startswith(mangled, "__cxa_") && return true     # Itanium ABI runtime helpers

    # vtable / typeinfo entries appear in the demangled output without parens
    startswith(demangled, "vtable for std::") && return true
    startswith(demangled, "typeinfo for std::") && return true
    startswith(demangled, "typeinfo name for std::") && return true
    startswith(demangled, "vtable for __cxxabiv1::") && return true
    startswith(demangled, "typeinfo for __cxxabiv1::") && return true

    return false
end

"""
    _stdlib_screened(mangled, demangled, api) -> Bool

Is this symbol kept out of the surface as the standard library's own
(`_is_stdlib_internal`)? Not when `api` names it: the functions a recipe's
`[types] instantiate` names (`_instantiated_symbols`) are its own lines, and
API whatever namespace they are in (`std::make_shared<T, A...>`, a member of
a library's `std::numeric_limits<T>` specialization). Asked by symbol, never
by a name pattern, everywhere the standard-library screen stands between the
symbol table and the wrapper.
"""
_stdlib_screened(mangled::AbstractString, demangled::AbstractString, api::AbstractSet{String}) =
    _is_stdlib_internal(mangled, demangled) && !(String(mangled) in api)

"""
Extract mangled symbol name from nm output.
"""
function extract_mangled_name(nm_output::String, demangled::String)::String
    # Try to find the mangled version
    for line in split(nm_output, '\n')
        if contains(line, " T ")
            parts = split(strip(line))
            if length(parts) >= 3
                # parts[3] is the mangled name
                return parts[3]
            end
        end
    end
    return demangled  # Fallback
end

"""
    _resolves_for_wrapper(lib_path, names; abi = host_record_abi()) -> Union{Nothing,Set{String}}

The `names` a generated wrapper finds when it looks a symbol up at run time
the way `StdStrings.destructor` does: through `lib_path`'s own handle (which
on ELF also searches the libraries it depends on), then in the C++ runtimes
the wrapper names for the host convention `abi`
(`StdStrings.cxx_runtime_libraries`).

**Answered from symbol tables; the library is never loaded here.** The build
loads a freshly linked library once, in `create_library`'s check
(`_assert_library_resolves`). A second load of the same file in one process
runs its static initializers a second time, and a library may refuse that:
ggml's installs a terminate handler and asserts it was not there already, so
a load here, at every extraction, aborted every build of llama.cpp. So:

- what the library's own handle gives is its dynamic table
  (`_runtime_defined_names`: `nm -D`, or the PE export directory);
- what its handle reaches through its dependencies, on ELF, is asked of the
  C++ runtimes it names as `DT_NEEDED` (`_needed_cxx_runtimes`), opened by
  soname: the copy already in the process, which is the one the library binds
  to when a wrapper loads it. A name only some other dependency defines is
  answered "not found", and the build then compiles its own function for it:
  never a constructor the wrapper will not find.

`nothing` when the tables cannot be read: "could not look".
"""
function _resolves_for_wrapper(lib_path::AbstractString, names; abi::Symbol = host_record_abi())
    found = _reached_through_handle(lib_path, names; abi = abi)
    found === nothing && return nothing
    want = unique(String[String(n) for n in names])
    return _found_in_runtimes!(found, want, StdStrings.cxx_runtime_libraries(abi))
end

"""
    _reached_through_handle(lib_path, names; abi = host_record_abi()) -> Union{Nothing,Set{String}}

The `names` a `dlsym` through `lib_path`'s own handle finds, read from symbol
tables with the library not loaded: what its dynamic table defines
(`_runtime_defined_names`), and on ELF, where a handle also searches the
libraries it depends on, what the C++ runtimes it names as `DT_NEEDED` define
(`_needed_cxx_runtimes`). `nothing` when the table cannot be read.
"""
function _reached_through_handle(lib_path::AbstractString, names; abi::Symbol = host_record_abi())
    want = unique(String[String(n) for n in names])
    defined = _runtime_defined_names(lib_path)
    defined === nothing && return nothing
    found = Set{String}(n for n in want if n in defined)
    return _found_in_runtimes!(found, want, _needed_cxx_runtimes(lib_path; abi = abi))
end

"Add to `found` the names of `want` a runtime library of `runtimes`, opened by name, defines."
function _found_in_runtimes!(found::Set{String}, want::Vector{String}, runtimes)
    for rt in runtimes
        rest = String[n for n in want if !(n in found)]
        isempty(rest) && break
        h = Libdl.dlopen(rt; throw_error = false)
        h === nothing && continue
        try
            for n in rest
                Libdl.dlsym(h, n; throw_error = false) === nothing || push!(found, n)
            end
        finally
            Libdl.dlclose(h)
        end
    end
    return found
end

"""
    _needed_sonames(dynamic_section) -> Vector{String}

The `DT_NEEDED` entries of GNU `readelf -d` output, in the file's order.
"""
_needed_sonames(dynamic_section::AbstractString) =
    String[String(m.captures[1]) for m in
           eachmatch(r"\(NEEDED\)\s+Shared library:\s*\[([^\]]+)\]", dynamic_section)]

"""
    _is_cxx_runtime_soname(soname) -> Bool

Whether a dependency is a C++ runtime (`libstdc++.so.6`, `libc++.so.1`,
`libc++abi.so.1`): the libraries a standard-library member can live in.
"""
_is_cxx_runtime_soname(soname::AbstractString) =
    occursin(r"^lib(?:stdc\+\+|c\+\+|c\+\+abi)\.so(?:\.|$)", soname)

"""
    _needed_libraries(lib_path) -> Vector{String}

The sonames an ELF library names as dependencies (`DT_NEEDED`), read from the
file: nothing is loaded. Empty where the dynamic section cannot be read.
"""
function _needed_libraries(lib_path::AbstractString)
    (out, code) = try
        BuildBridge.execute("readelf", ["-d", String(lib_path)])
    catch
        return String[]
    end
    return code == 0 ? _needed_sonames(out) : String[]
end

"""
    _needed_cxx_runtimes(lib_path; abi = host_record_abi()) -> Vector{String}

The C++ runtimes an ELF library names as dependencies, by soname. Empty under
`:win64` (a DLL's handle reaches no dependency, and
`StdStrings.cxx_runtime_libraries` names its runtimes) and where the dynamic
section cannot be read.
"""
_needed_cxx_runtimes(lib_path::AbstractString; abi::Symbol = host_record_abi()) =
    abi === :win64 ? String[] : filter(_is_cxx_runtime_soname, _needed_libraries(lib_path))
