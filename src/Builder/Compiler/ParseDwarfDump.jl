# Compiler/ParseDwarfDump.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# `parse_dwarf_dump`, the parser of GNU binutils' DWARF dump format, and its
# line-level helpers. Not `Builder/DWARFParser.jl`, which reads llvm-dwarfdump.

"""
    _die_byte_size(ref, type_refs; base_sizes) -> Int

Byte size of the type DIE at `ref` in `parse_dwarf_dump`'s DIE table,
following the chain DWARF spells a type with: a typedef or a `const`,
`volatile`, `restrict` or `_Atomic` qualifier to its target; an enum, struct,
class or union to its `DW_AT_byte_size`; an array to its element times its
extents; a pointer or reference to 8; a base type to its own `DW_AT_byte_size`
(`base_sizes`, by DIE offset), else `get_type_size` of its name. `0` when the
chain ends somewhere unmeasured.

`get_type_size` answers only for spelled primitives. A member whose type is an
enum, a typedef of a record, or an array of records came out with size 0, and
GeneratorCpp's layout proof then gave up and emitted the enclosing record as a
byte blob.
"""
function _die_byte_size(ref, type_refs; base_sizes::AbstractDict = Dict{String,Int}(),
                        visited::Set{String} = Set{String}())::Int
    (ref isa AbstractString && !(ref in visited)) || return 0
    push!(visited, ref)
    info = get(type_refs, ref, nothing)
    info isa AbstractString && return get(base_sizes, ref, get_type_size(info))
    info isa Dict || return 0
    kind = get(info, "kind", nothing)
    kind in ("pointer", "reference", "rvalue_reference") && return 8
    if kind in ("struct", "class", "union", "enum")
        bs = get(info, "byte_size", nothing)
        bs === nothing && return 0
        s = string(bs)
        return something(startswith(s, "0x") ? tryparse(Int, s[3:end]; base = 16) : tryparse(Int, s), 0)
    end
    follow(r) = _die_byte_size(r, type_refs; base_sizes, visited)
    kind in ("typedef", "const", "volatile", "restrict", "atomic") && return follow(get(info, "target", nothing))
    if kind == "array"
        # A vector DIE's own byte_size wins over lanes × element: clang writes
        # it when the lanes do not fill the vector (`ext_vector_type(3)` of
        # float is 16 bytes, not 12), and nothing else carries that fact.
        bs = get(info, "byte_size", nothing)
        if bs !== nothing
            s = string(bs)
            n = startswith(s, "0x") ? tryparse(Int, s[3:end]; base = 16) : tryparse(Int, s)
            n !== nothing && n > 0 && return n
        end
        dims = get(info, "dimensions", [])
        isempty(dims) && return 0
        return follow(get(info, "element_type", nothing)) * prod(Int.(dims))
    end
    return 0
end

"""
    _declared_enum_member!(member_resolved, ref, type_refs, defined_enums, resolve) -> Nothing

A record member held BY VALUE (through `const`, typedefs and array extents) of
an enum this library's DWARF only DECLARES (`enum class Conv : unsigned char;`
with its enumerators nowhere: `DW_AT_declaration`, no `DW_TAG_enumerator`), and
of no enum defined anywhere in the dump under that name (`defined_enums`):
such an enum has no `__enum__` entry, so every reader of the member met a name
that is neither a scalar nor a record, and a record holding one could not cross
a call by value (Abseil's `FormatConversionSpecImpl.conv_`).

A declaration still has the size of the integer it is (`DW_AT_byte_size`), and
a member needs no more: the member's `c_type` becomes that integer's spelling
(its `DW_AT_type` where clang writes one; else unsigned, since a declaration
does not say), so the record's layout, the SysV and AAPCS64 classifiers, the
thunk's struct body and the Julia struct read an integer of that width. The
enum's name stays on the member as `declared_enum`. Without a size the member
is left as it was, marked `declared_enum`, and the classifier's refusal says
the enum is only declared. Only the member moves: a parameter or return of
such an enum, whose narrow integer the caller extends by a signedness the
declaration does not give, keeps what it had.
"""
function _declared_enum_member!(member_resolved::AbstractDict, ref, type_refs, defined_enums, resolve)
    info = nothing
    seen = Set{String}()
    r = ref
    while r isa AbstractString && !(r in seen)
        push!(seen, r)
        d = get(type_refs, r, nothing)
        d isa Dict || return nothing
        kind = get(d, "kind", nothing)
        if kind == "enum"
            info = d
            break
        end
        kind in ("typedef", "const", "volatile", "atomic") || kind == "array" || return nothing
        r = kind == "array" ? get(d, "element_type", nothing) : get(d, "target", nothing)
    end
    info === nothing && return nothing
    get(info, "declaration", false) == true || return nothing
    isempty(get(info, "enumerators", [])) || return nothing
    name = String(get(info, "name", ""))
    (isempty(name) || name in ("unknown", "unknown_enum") || name in defined_enums) && return nothing
    c_type = String(member_resolved["c_type"])
    m = match(Regex("^((?:(?:const|volatile)\\s+)*)" * _regex_escape(name) * "((?:\\s*\\[\\d*\\])*)\$"), c_type)
    m === nothing && return nothing
    member_resolved["declared_enum"] = name
    bs = get(info, "byte_size", nothing)
    n = bs === nothing ? nothing : _parse_dwarf_int(bs)
    (n === nothing || !(n in (1, 2, 4, 8))) && return nothing
    ut = get(info, "underlying_type", nothing)
    int_c = ut === nothing ? "" : String(resolve(String(ut), type_refs))
    if get_type_size(int_c) != n
        int_c = n == 1 ? "unsigned char" : n == 2 ? "unsigned short" : n == 4 ? "unsigned int" : "unsigned long long"
    end
    member_resolved["c_type"] = String(m.captures[1]) * int_c * String(m.captures[2])
    return nothing
end

_regex_escape(s::AbstractString) = replace(String(s), r"([\\^$.|?*+()\[\]{}])" => s"\\\1")

function _parse_dwarf_int(v)
    v isa Integer && return Int(v)
    s = strip(string(v))
    return startswith(s, "0x") ? tryparse(Int, s[3:end]; base = 16) : tryparse(Int, s)
end

"""
    _arity_sample(msgs; limit=20) -> String

Render an arity-mismatch list for a log message, capped.

The under-count list is per-symbol and, on a C++ library, effectively unbounded:
llama.cpp produced **73,570 lines** in a single `@warn` — every inlined
libstdc++ destructor and lambda with a declaration-only DIE — which buried the
compile and link output that actually needed reading. The count is the signal;
the names are a sample. Sorted first so the sample is stable across runs.
"""
function _arity_sample(msgs::Vector{String}; limit::Int=20)::String
    sorted = sort(msgs)
    shown = join(first(sorted, limit), "\n  ")
    length(sorted) <= limit && return shown
    return "$shown\n  … and $(length(sorted) - limit) more (of $(length(sorted)) total)"
end

"""
    check_param_arity!(return_types, die_param_counts)

Fail loudly when an extracted signature disagrees with the DIE tree it came from.

The parameter list drives the emitted `ccall` argument tuple, so a count that
does not match the subprogram DIE's own `DW_TAG_formal_parameter` children is a
wrong-ABI call the caller cannot see — it type-checks, links, and corrupts the
stack at runtime. `die_param_counts` is the independent witness: a plain count
off the readelf tree depth, not derived from the name/type extraction path.

Over-count (a phantom parameter, as in the `free_opaque` leak) always aborts.
Under-count is reported as a warning: a declaration-only DIE legitimately
carries unnamed parameters that nothing can be extracted from, and the
definition DIE elsewhere in the dump is what supplies the real list.
"""
function check_param_arity!(return_types::Dict{String,Dict{String,Any}}, die_param_counts::Dict{String,Int})
    phantom = String[]
    dropped = String[]

    for (key, info) in return_types
        haskey(die_param_counts, key) || continue  # never opened as a subprogram DIE
        extracted = length(get(info, "parameters", []))
        in_die = die_param_counts[key]
        extracted == in_die && continue
        msg = "$key: extracted $extracted, DIE tree has $in_die"
        extracted > in_die ? push!(phantom, msg) : push!(dropped, msg)
    end

    if !isempty(dropped)
        @warn """
        DWARF parameter extraction dropped parameters present in the DIE tree.
        Wrappers for these functions will be called with too few arguments:
          $(_arity_sample(dropped))"""
    end

    if !isempty(phantom)
        error("""
        DWARF parameter extraction produced phantom parameters not in the DIE tree.
        This emits a ccall with the wrong argument tuple — refusing to continue:
          $(_arity_sample(phantom))
        The DIE tree is authoritative; the extraction walk mis-attributed \
        parameters from a neighbouring DIE.""")
    end

    return nothing
end

"""
    _dwarf_count(line) -> Union{Int,Nothing}

The unsigned constant of an attribute line, `: 19` or `: 0x10000`. GNU readelf
prints a constant by the size it is stored in: one or two bytes in decimal,
four or eight in hex. An array bound read as decimal only took the `0` of
`0x10000`, and every array of 65536 elements or more (lz4's hash tables,
miniz's dictionaries, pcre2's frames) had no elements and no size.
"""
function _dwarf_count(line::AbstractString)::Union{Int,Nothing}
    m = match(r":\s*(0x[0-9a-fA-F]+|\d+)", line)
    m === nothing && return nothing
    v = m.captures[1]
    return startswith(v, "0x") ? parse(Int, v[3:end]; base = 16) : parse(Int, v)
end

# The lines of a dump, one at a time: of a dumper's text without a vector of
# them, or straight off libdw's walk (`LibDW.DumpLines`), which never holds
# the text at all. The parser makes three passes, so a source is iterated
# three times.
_dump_lines(output::AbstractString) = eachsplit(output, '\n')
_dump_lines(output) = output                      # lines already (`LibDW.DumpLines`)

"""
    _subprogram_linkages(output) -> (; linkage_by_offset, file_local)

What the second pass has to know of every subprogram DIE BEFORE it walks them.

`linkage_by_offset` is each one's `DW_AT_linkage_name`: a definition names its
declaration by offset (`DW_AT_specification`), and the declaration can come
later in the unit. Clang 22 put a class's DIE after the out-of-line definitions
of its members for one fixture, so each definition's reference pointed forward,
the definition was dropped whole, and every member of the class kept the
declaration's facts alone: no parameter names, and a static member wrapped with
a receiver (CI's LLVM 22 cells, 2026-11-15; clang 18 and 23 emit the class
first).

`file_local` is the offsets of the functions only their own file can call (a
C `static` function): a name, no `DW_AT_external`, and no reference to a DIE
that holds the rest (`DW_AT_specification`, `DW_AT_abstract_origin`). A C function's key is its bare name, so `static int
half(int)` in one file and the exported `double half(double)` of another were
one entry, and whichever came last in the dump gave the exported symbol its
signature: `half(3)` was called as `Cint(Cint)` and returned garbage with no
error (capstone, 2026-12-30). Known up front because clang writes
`DW_AT_external` after `DW_AT_type`, where the entry is made. A C++ function's
`static` is in its symbol (`_ZL4halfi`, `_ZN12_GLOBAL__N_14halfEi`), which no
exported function has, so those entries stand and are asked for by nobody. The
one C++ function clang gives a bare name alone is a member of a type local to a
function: `half` in a local struct gave its return type to `extern "C" half`.
"""
function _subprogram_linkages(output)
    linkage_by_offset = Dict{String,String}()
    file_local = Set{String}()
    sub = nothing                         # the open subprogram DIE's offset
    name = nothing                        # its key: linkage name, else name
    reachable = false                     # external, or completed by another DIE
    close_die!() = (sub !== nothing && name !== nothing && !reachable && !startswith(name, "_Z") &&
                    push!(file_local, sub); nothing)
    for line in _dump_lines(output)
        h = match(r"^\s*<\d+><([0-9a-fA-F]+)>: Abbrev Number", line)
        if h !== nothing
            close_die!()
            sub = occursin("DW_TAG_subprogram", line) ? "0x" * h.captures[1] : nothing
            name = nothing
            reachable = false
        elseif sub === nothing
            continue
        elseif occursin("DW_AT_linkage_name", line)
            m = match(r":\s*([^:\s]+)\s*$", line)
            m === nothing || (name = linkage_by_offset[sub] = String(m.captures[1]))
        elseif occursin("DW_AT_name", line)
            name === nothing && (name = "")
        elseif occursin("DW_AT_external", line) || occursin("DW_AT_specification", line) ||
               occursin("DW_AT_abstract_origin", line)
            reachable = true
        end
    end
    close_die!()
    return (; linkage_by_offset, file_local)
end

"""
    parse_dwarf_dump(output) -> (return_types, struct_defs, global_vars, typedef_table, record_abi, pointee_records, type_typedefs)

Parse a GNU `readelf --debug-dump=info` dump into the type/signature tables.

Split out from [`extract_dwarf_return_types`](@ref) so DIE-tree attribution can
be pinned with synthetic dumps — no compiler, binary, or fixture build needed.
See `test/test_dwarf_attribution.jl`.

`file_tables` (one `index => path` map per CU, from [`_dwarf_file_tables`](@ref))
enables the system-header provenance filter: a type declared in a toolchain
header is dropped instead of emitted. Omitted — as every synthetic-dump test
does — the filter simply does not run, and parsing behaves exactly as before.

`named` are the types a C recipe's `[types] records` lists, by name without
`struct`/`union`/`enum`: one a system header declares keeps its layout and its
typedef's name, as if the library had declared it.
"""
function parse_dwarf_dump(output::Union{AbstractString, LibDW.DumpLines};
                          file_tables::Vector{Dict{Int,String}}=Vector{Dict{Int,String}}(),
                          exported::Union{Nothing,AbstractSet{String}}=nothing,
                          api::AbstractSet{String}=Set{String}(),
                          named::AbstractSet{String}=Set{String}()
                         )::Tuple{Dict{String,Dict{String,Any}}, Dict{String,Dict{String,Any}}, Dict{String,Any}, Dict{String,String}, Dict{String,Dict{String,Any}}, Dict{String,Dict{String,Any}}, Dict{String,Vector{Any}}}
    # Which CU we are inside, 1-based; readelf emits line programs and DIEs in the
    # same section order, so the Nth "Compilation Unit @ offset" uses the Nth table.
    cu_index = 0
    cu_comp_dir = ""
    return_types = Dict{String,Dict{String,Any}}()

    # Parse DWARF output to extract type information
    # Strategy: Find DW_TAG_subprogram entries, extract linkage_name and return type

    current_function = nothing
    current_linkage_name = nothing
    type_refs = Dict{String,Any}()  # offset => type_name (String) or type_info (Dict)
    base_byte_size = Dict{String,Int}()  # base-type offset => DW_AT_byte_size

    # First pass: Build type reference table
    # We need to handle: base types, pointer types, const types, reference types
    offset_to_kind = Dict{String,Symbol}()  # Track what kind each offset is
    current_type_offset = nothing  # Track current type/struct being processed
    current_struct_context = nothing  # Track parent struct for members

    # The open DW_TAG_subroutine_type, its depth, and whether the open DIE is one
    # of its formal parameters (a direct child). Its parameter types are
    # collected here, in dump order, and not in pass 2: pass 2 resolves each
    # signature as it meets it, and clang emits a subroutine type after the
    # first function that takes it, so a list built there would be complete for
    # some signatures and empty for others. Pass 2 never collected one at all,
    # so every function pointer was `function_ptr(R)*`.
    current_subroutine_offset = nothing
    current_subroutine_depth = nothing
    subroutine_param_open = false

    # Depth-indexed context: readelf DIE headers carry the tree depth
    # (`<2><2331>: ...`). A member/enumerator/inheritance DIE at depth d
    # belongs to the type DIE last seen at depth d-1. The flat
    # current_struct_context alone mis-attributes members that FOLLOW a
    # nested type definition (e.g. `Type m_type; enum Type {...}; float
    # m_radius;` — clang emits the nested enum DIE between the two members,
    # the context flipped to the enum and never restored, and m_radius
    # silently vanished from the class; found via box2d b2Shape).
    context_by_depth = Dict{Int,String}()
    function set_ctx_at_depth!(depth::Int, off::String)
        context_by_depth[depth] = off
        for k in collect(keys(context_by_depth))
            k > depth && delete!(context_by_depth, k)
        end
    end
    parent_ctx(depth::Union{Int,Nothing}) =
        depth === nothing ? current_struct_context :
        get(context_by_depth, depth - 1, current_struct_context)
    function die_depth(line)
        m = match(r"<(\d+)><[^>]+>", line)
        m === nothing ? nothing : parse(Int, m.captures[1])
    end

    # The DIE a record, enum or namespace is declared in, for the `scope` the
    # metadata gives each record (`_scope_of`): the namespace or record last
    # opened one level up, provided it is also the DIE last opened there. A
    # subprogram sets no context, so a record local to a function would read a
    # stale namespace or record at its parent depth; the header tracker below
    # catches that and the record gets no scope (`missing`, unknown) rather
    # than a wrong one. `nothing` is the global scope, at depth 1.
    last_die_by_depth = Dict{Int,String}()
    function scope_parent(depth::Union{Int,Nothing})
        depth === nothing && return missing
        depth <= 1 && return nothing
        c = get(context_by_depth, depth - 1, nothing)
        c === nothing && return missing
        return get(last_die_by_depth, depth - 1, nothing) == c ? c : missing
    end

    # Flush a completed member into its parent struct's members array.
    # Called on each new DW_TAG_* to ensure all attributes (name, type, offset)
    # are collected before the member dict is copied to the parent.
    function flush_pending_member()
        if !haskey(type_refs, "_pending_member_offset")
            return
        end
        mo = type_refs["_pending_member_offset"]
        if haskey(type_refs, mo) && isa(type_refs[mo], Dict) && get(type_refs[mo], "kind", "") == "member"
            mi = type_refs[mo]
            parent_off = get(mi, "parent", nothing)
            if !isnothing(parent_off) && haskey(type_refs, parent_off) &&
               isa(type_refs[parent_off], Dict) && haskey(type_refs[parent_off], "members")
                # A NAMELESS member is kept here rather than dropped: a C11
                # anonymous `union {...};` / `struct {...};` member has no
                # DW_AT_name, and dropping it lost the entire embedded tree.
                # It gets a synthetic field name later (the anonymous-aggregate
                # pass, which runs once the whole dump is parsed and the member's
                # type DIE — emitted AFTER the member that references it — can
                # finally be inspected); anything still nameless there is purged.
                if !isnothing(mi["type"])
                    existing_names = [m["name"] for m in type_refs[parent_off]["members"]]
                    if isnothing(mi["name"]) || !(mi["name"] in existing_names)
                        member_dict = Dict{String, Any}(
                            "name" => mi["name"],
                            "type" => mi["type"],
                            "offset" => mi["offset"]
                        )
                        for bf_key in ["bit_size", "data_bit_offset", "bit_offset_legacy", "alignment", "artificial"]
                            if haskey(mi, bf_key)
                                member_dict[bf_key] = mi[bf_key]
                            end
                        end
                        push!(type_refs[parent_off]["members"], member_dict)
                    end
                end
            end
        end
        delete!(type_refs, "_pending_member_offset")
    end

    member_def_scan = _MemberDefScan()
    for line in _dump_lines(output)
        line = strip(line)

        # CU boundary — DW_AT_decl_file indices are CU-relative, so the table must
        # advance with them.
        if startswith(line, "Compilation Unit @")
            cu_index += 1
            cu_comp_dir = ""
        end
        # The unit's compilation directory: what a relative file name in its
        # line table is relative to. DWARF 5 puts that directory in the table
        # (entry 0) and the names come out absolute; DWARF 4 does not.
        if contains(line, "DW_AT_comp_dir")
            cm = match(r"DW_AT_comp_dir\s*:\s*(?:\([^)]*\):\s*)?(.*)$", line)
            cm === nothing || (cu_comp_dir = String(strip(cm.captures[1])))
        end
        # Where a record's members are defined, when not where it is declared.
        isempty(file_tables) || _member_def_line!(member_def_scan, line, cu_index, cu_comp_dir, file_tables)

        # Track ANY tag to avoid attribute pollution
        # Tags have format: <level><offset>: Abbrev Number: N (DW_TAG_*)
        if contains(line, "DW_TAG_")
            # Flush any pending member before starting a new tag
            flush_pending_member()
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                tag_offset = "0x" * offset_match.captures[1]
                type_refs["last_tag_offset"] = tag_offset  # Always update for ANY tag
                let d = die_depth(line)
                    d === nothing || (last_die_by_depth[d] = tag_offset)
                end
            end
        end

        # A DIE header, terminators included, ends the previous DIE's attributes,
        # and a header back at the subroutine type's depth or above ends its
        # children. A direct child is a parameter, or `...`.
        let hm = match(r"^<(\d+)><[^>]+>", line)
            if hm !== nothing
                subroutine_param_open = false
                hdr_depth = parse(Int, hm.captures[1])
                if current_subroutine_depth !== nothing && hdr_depth <= current_subroutine_depth
                    current_subroutine_offset = nothing
                    current_subroutine_depth = nothing
                elseif current_subroutine_depth !== nothing && hdr_depth == current_subroutine_depth + 1
                    if contains(line, "DW_TAG_formal_parameter")
                        subroutine_param_open = true
                    elseif contains(line, "DW_TAG_unspecified_parameters")
                        type_refs[current_subroutine_offset]["variadic"] = true
                    end
                end
            end
        end
        if subroutine_param_open && contains(line, "DW_AT_type")
            pm = match(r"<(0x[^>]+)>", line)
            pm === nothing || push!(type_refs[current_subroutine_offset]["parameters"], String(pm.captures[1]))
            subroutine_param_open = false
        end

        # Record where a type was DECLARED. This is the only provenance DWARF
        # carries, and it is what separates a type the project defines from one
        # `#include <iostream>` dragged in: hello_world.cpp declares ZERO types,
        # yet six reach the wrapper (`max_align_t`, `__mbstate_t`, `ldiv_t`, …)
        # along with accessors and exports for them. Functions never had this
        # problem because they are gated by `nm --defined-only`; types had no
        # gate at all.
        if contains(line, "DW_AT_decl_file") && !isempty(file_tables) &&
           haskey(type_refs, "last_tag_offset")
            fm = match(r"DW_AT_decl_file\s*:?\s*(\d+)", line)
            if !isnothing(fm) && 1 <= cu_index <= length(file_tables)
                tgt = type_refs["last_tag_offset"]
                if haskey(type_refs, tgt) && isa(type_refs[tgt], Dict)
                    path = get(file_tables[cu_index], parse(Int, fm.captures[1]), "")
                    (!isempty(path) && !isabspath(path) && !isempty(cu_comp_dir)) &&
                        (path = joinpath(cu_comp_dir, path))
                    isempty(path) || (type_refs[tgt]["decl_file_path"] = path)
                end
            end
        end

        # Extract base type definitions (DW_TAG_base_type)
        # Example: <1><27>: Abbrev Number: 2 (DW_TAG_base_type)
        if contains(line, "DW_TAG_base_type")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                current_type_offset = "0x" * offset_match.captures[1]
                type_refs[current_type_offset] = "unknown"
                offset_to_kind[current_type_offset] = :base
            end
        end

        # Extract pointer type definitions (DW_TAG_pointer_type)
        # Example: <1><9f6>: Abbrev Number: 40 (DW_TAG_pointer_type)
        #          <9f7>   DW_AT_type        : <0x41>
        if contains(line, "DW_TAG_pointer_type")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                current_type_offset = "0x" * offset_match.captures[1]
                type_refs[current_type_offset] = Dict{String,Any}("kind" => "pointer", "target" => nothing)
                offset_to_kind[current_type_offset] = :pointer
            end
        end

        # Extract const type definitions (DW_TAG_const_type)
        # Example: <1><41>: Abbrev Number: 5 (DW_TAG_const_type)
        #          <42>   DW_AT_type        : <0x46>
        if contains(line, "DW_TAG_const_type")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                current_type_offset = "0x" * offset_match.captures[1]
                type_refs[current_type_offset] = Dict{String,Any}("kind" => "const", "target" => nothing)
                offset_to_kind[current_type_offset] = :const
            end
        end

        # Extract reference type definitions (DW_TAG_reference_type)
        if contains(line, "DW_TAG_reference_type")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                current_type_offset = "0x" * offset_match.captures[1]
                type_refs[current_type_offset] = Dict{String,Any}("kind" => "reference", "target" => nothing)
                offset_to_kind[current_type_offset] = :reference
            end
        end

        # `T&&` (DW_TAG_rvalue_reference_type). An address at the ABI level, exactly
        # like `T&`, and it resolves to `T&&` so every mapper sees a reference. It
        # was unmodelled, so a move constructor's `T&&` parameter resolved to
        # "unknown": `Any` in the signature, and an untyped slot in the thunk.
        # `contains(line, "DW_TAG_reference_type")` above does not match this tag.
        if contains(line, "DW_TAG_rvalue_reference_type")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                current_type_offset = "0x" * offset_match.captures[1]
                type_refs[current_type_offset] = Dict{String,Any}("kind" => "rvalue_reference", "target" => nothing)
                offset_to_kind[current_type_offset] = :reference
            end
        end

        # Qualifiers that change nothing at the call boundary: `restrict`,
        # `volatile`, `_Atomic`. Each is its own DIE in the type chain
        # (`a: restrict → pointer → const → int`), exactly like `const`, and
        # each is resolved straight through to its target (see resolve_type).
        #
        # Without an entry here the DIE has no `type_refs` slot at all, so
        # `resolve_type` answers "unknown" for everything behind it. For
        # `restrict` that is the PARAMETER itself — the qualifier sits on the
        # pointer — so `int *restrict a` mapped to `Any`, and `Any` in a ccall
        # argument tuple passes a boxed `jl_value_t*`: the callee read Julia's
        # object header as its array. Silent garbage on Tier 3, and
        # `Malformed llvmcall` on Tier 1. Hub cglm shipped 58 of these
        # (`glmc_mat4_make(const float *__restrict src, …)`).
        #
        # `_Atomic T` is transparent only for scalars ≤ 8 bytes, which is where
        # x86-64 gives it T's size and alignment. An `_Atomic` struct can be
        # padded larger than T; its enclosing layout still comes out right,
        # because member offsets and `byte_size` are read from DWARF, not
        # recomputed from the member types.
        let qm = match(r"\(DW_TAG_(restrict|volatile|atomic)_type\)", line)
            if !isnothing(qm)
                offset_match = match(r"<\d+><([^>]+)>", line)
                if !isnothing(offset_match)
                    current_type_offset = "0x" * offset_match.captures[1]
                    type_refs[current_type_offset] = Dict{String,Any}(
                        "kind" => String(qm.captures[1]), "target" => nothing)
                    offset_to_kind[current_type_offset] = :qualifier
                end
            end
        end

        # Extract struct type definitions (DW_TAG_structure_type)
        # Example: <1><1f5f3e>: DW_TAG_structure_type
        #          DW_AT_name: "Vector3d"
        #          DW_AT_byte_size: 0x18
        if contains(line, "DW_TAG_structure_type")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                current_type_offset = "0x" * offset_match.captures[1]
                current_struct_context = current_type_offset  # Set context for members
                set_ctx_at_depth!(something(die_depth(line), 1), current_type_offset)
                # Store struct info as a dict with members array
                type_refs[current_type_offset] = Dict{String,Any}(
                    "kind" => "struct",
                    "name" => "unknown_struct",
                    "members" => [],
                    "scope_parent" => scope_parent(die_depth(line))
                )
                offset_to_kind[current_type_offset] = :struct
            end
        end

        # Extract union type definitions (DW_TAG_union_type)
        if contains(line, "DW_TAG_union_type")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                current_type_offset = "0x" * offset_match.captures[1]
                current_struct_context = current_type_offset  # Set context for members
                set_ctx_at_depth!(something(die_depth(line), 1), current_type_offset)
                # Store union info as a dict with members array
                type_refs[current_type_offset] = Dict{String,Any}(
                    "kind" => "union",
                    "name" => "unknown_union",
                    "members" => [],
                    "scope_parent" => scope_parent(die_depth(line))
                )
                offset_to_kind[current_type_offset] = :struct  # Treat as struct for generic handling
            end
        end

        # Extract class type definitions (DW_TAG_class_type)
        # Similar to struct, C++ distinguishes but for our purposes treat the same
        if contains(line, "DW_TAG_class_type")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                current_type_offset = "0x" * offset_match.captures[1]
                current_struct_context = current_type_offset  # Set context for members
                set_ctx_at_depth!(something(die_depth(line), 1), current_type_offset)
                # Store class info as a dict with members array
                type_refs[current_type_offset] = Dict{String,Any}(
                    "kind" => "class",
                    "name" => "unknown_class",
                    "members" => [],
                    "scope_parent" => scope_parent(die_depth(line))
                )
                offset_to_kind[current_type_offset] = :class
            end
        end

        # Extract enum type definitions (DW_TAG_enumeration_type)
        # Example: <1><abc>: DW_TAG_enumeration_type
        #          DW_AT_name: "Color"
        #          DW_AT_type: <0x27>  (underlying type, e.g., int)
        #          DW_AT_byte_size: 0x04
        if contains(line, "DW_TAG_enumeration_type")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                current_type_offset = "0x" * offset_match.captures[1]
                current_struct_context = current_type_offset  # Use for enumerators
                set_ctx_at_depth!(something(die_depth(line), 1), current_type_offset)
                # Store enum info as a dict with enumerators array
                type_refs[current_type_offset] = Dict{String,Any}(
                    "kind" => "enum",
                    "name" => "unknown_enum",
                    "underlying_type" => nothing,
                    "byte_size" => nothing,
                    "enumerators" => [],
                    "scope_parent" => scope_parent(die_depth(line))
                )
                offset_to_kind[current_type_offset] = :enum
            end
        end

        # Extract array type definitions (DW_TAG_array_type)
        # Example: <1><def>: DW_TAG_array_type
        #          DW_AT_type: <0x27>  (element type)
        if contains(line, "DW_TAG_array_type")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                current_type_offset = "0x" * offset_match.captures[1]
                # Store array info with element type and dimensions
                type_refs[current_type_offset] = Dict{String,Any}(
                    "kind" => "array",
                    "element_type" => nothing,
                    "dimensions" => []
                )
                offset_to_kind[current_type_offset] = :array
            end
        end

        # Extract array subrange (dimensions)
        # Example: <2><xyz>: DW_TAG_subrange_type
        #          DW_AT_type: <0x123>  (index type)
        #          DW_AT_upper_bound: 8  (for array[9])
        if contains(line, "DW_TAG_subrange_type")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                subrange_offset = "0x" * offset_match.captures[1]
                type_refs[subrange_offset] = Dict{String,Any}(
                    "kind" => "subrange",
                    "upper_bound" => nothing,
                    "parent" => current_type_offset  # Link to parent array
                )
                offset_to_kind[subrange_offset] = :subrange
            end
        end

        # Extract enumerator (enum member)
        # Example: <2><ghi>: DW_TAG_enumerator
        #          DW_AT_name: "Red"
        #          DW_AT_const_value: 0
        if contains(line, "DW_TAG_enumerator")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                enumerator_offset = "0x" * offset_match.captures[1]
                type_refs[enumerator_offset] = Dict{String,Any}(
                    "kind" => "enumerator",
                    "name" => nothing,
                    "value" => nothing,
                    "parent" => parent_ctx(die_depth(line))  # Track which enum this belongs to
                )
                offset_to_kind[enumerator_offset] = :enumerator
            end
        end

        # Extract subroutine type (function pointer signature)
        # Example: <1><jkl>: DW_TAG_subroutine_type
        #          DW_AT_type: <0x27>  (return type)
        #          <2><jkm>: DW_TAG_formal_parameter  (a parameter; see above)
        if contains(line, "DW_TAG_subroutine_type")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                current_type_offset = "0x" * offset_match.captures[1]
                current_subroutine_offset = current_type_offset  # Track for param collection
                current_subroutine_depth = something(die_depth(line), 1)
                # Store function signature info
                type_refs[current_type_offset] = Dict{String,Any}(
                    "kind" => "subroutine",
                    "return_type" => nothing,
                    "parameters" => []
                )
                offset_to_kind[current_type_offset] = :subroutine
            end
        end

        # Extract typedef (type aliases)
        # Example: <1><390>: Abbrev Number: 34 (DW_TAG_typedef)
        #          <391>   DW_AT_type        : <0x398>
        #          <395>   DW_AT_name        : int32_t
        if contains(line, "DW_TAG_typedef")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                current_type_offset = "0x" * offset_match.captures[1]
                # Store typedef info - will resolve to underlying type
                type_refs[current_type_offset] = Dict{String,Any}(
                    "kind" => "typedef",
                    "name" => nothing,
                    "target" => nothing,
                    "scope_parent" => scope_parent(die_depth(line))
                )
                offset_to_kind[current_type_offset] = :typedef
            end
        end

        # Extract inheritance (base class)
        # Example: <2><218>: DW_TAG_inheritance
        #          <219>   DW_AT_type        : <0x135>  (base class ref)
        #          <21d>   DW_AT_data_member_location: 0
        #          <21e>   DW_AT_accessibility: DW_ACCESS_public
        if contains(line, "DW_TAG_inheritance")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                inheritance_offset = "0x" * offset_match.captures[1]
                type_refs[inheritance_offset] = Dict{String,Any}(
                    "kind" => "inheritance",
                    "base_type" => nothing,
                    "offset" => 0,
                    "accessibility" => "public",  # default
                    "parent" => parent_ctx(die_depth(line))
                )
                offset_to_kind[inheritance_offset] = :inheritance
            end
        end

        # A subprogram is the context of its own children. Without this the
        # context at its depth stayed the record seen there last, and a
        # function template's parameters (`replibuild_force::del<T>`'s `T`)
        # were filed under that record, so a record's `template_params`
        # followed the order of the compile units.
        if contains(line, "DW_TAG_subprogram")
            sub_match = match(r"<(\d+)><([^>]+)>", line)
            isnothing(sub_match) ||
                set_ctx_at_depth!(parse(Int, sub_match.captures[1]), "subprogram:0x" * sub_match.captures[2])
        end

        # Extract template type parameter
        # Example: <2><2448>: DW_TAG_template_type_parameter
        #          <2449>   DW_AT_type        : <0x1d9>  (actual type in instantiation)
        #          <244d>   DW_AT_name        : T
        if contains(line, "DW_TAG_template_type_param")   # binutils: _param; llvm-dwarfdump: _parameter (a prefix match takes both)
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                template_offset = "0x" * offset_match.captures[1]
                type_refs[template_offset] = Dict{String,Any}(
                    "kind" => "template_type",
                    "name" => nothing,
                    "type" => nothing,
                    "parent" => parent_ctx(die_depth(line))
                )
                offset_to_kind[template_offset] = :template_type
            end
        end

        # Extract template value parameter
        # Example: <2><247b>: DW_TAG_template_value_parameter
        #          <247c>   DW_AT_type        : <0x1d9>
        #          <2480>   DW_AT_name        : N
        #          <2481>   DW_AT_const_value : 10
        if contains(line, "DW_TAG_template_value_param")  # both spellings, as above
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                template_offset = "0x" * offset_match.captures[1]
                type_refs[template_offset] = Dict{String,Any}(
                    "kind" => "template_value",
                    "name" => nothing,
                    "type" => nothing,
                    "value" => nothing,
                    "parent" => parent_ctx(die_depth(line))
                )
                offset_to_kind[template_offset] = :template_value
            end
        end

        # Extract namespace
        # Example: <1><8bf>: DW_TAG_namespace
        #          <8c0>   DW_AT_name        : math
        if contains(line, "DW_TAG_namespace")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                ns_offset = "0x" * offset_match.captures[1]
                type_refs[ns_offset] = Dict{String,Any}(
                    "kind" => "namespace",
                    "name" => nothing,
                    "scope_parent" => scope_parent(die_depth(line))
                )
                offset_to_kind[ns_offset] = :namespace
                # A namespace is a scope the records under it are declared in.
                set_ctx_at_depth!(something(die_depth(line), 1), ns_offset)
            end
        end

        # Extract type name for base types, structs, classes, enums, and new types
        # Example: <28>   DW_AT_name        : (indexed string: 0x3): int
        if contains(line, "DW_AT_name") && haskey(type_refs, "last_tag_offset")
            tag_offset = type_refs["last_tag_offset"]
            if haskey(offset_to_kind, tag_offset) && offset_to_kind[tag_offset] in [:base, :struct, :class, :enum, :enumerator, :typedef, :template_type, :template_value, :namespace]
                name_match_quotes = match(r"DW_AT_name\s*\(\"([^\"]+)\"\)", line)
                type_name = ""
                if !isnothing(name_match_quotes)
                    type_name = String(name_match_quotes.captures[1])
                else
                    name_match = match(r"DW_AT_name\s*:\s*(?:\([^)]*\):\s*)?(.*)$", line)
                    if !isnothing(name_match)
                        type_name = String(strip(name_match.captures[1]))
                    end
                end
                
                if !isempty(type_name)
                    if offset_to_kind[tag_offset] == :base
                        # Base types are stored as simple strings. DWARF names
                        # every `_Complex` width `complex`; the byte size (which
                        # may already have been seen) is what distinguishes them.
                        if type_name == "complex"
                            type_name = _complex_base_name(get(base_byte_size, tag_offset, 0))
                        end
                        type_refs[tag_offset] = type_name
                    elseif offset_to_kind[tag_offset] in [:struct, :class, :enum, :typedef, :template_type, :template_value, :namespace]
                        # These types are dicts - update the name field
                        if haskey(type_refs, tag_offset) && isa(type_refs[tag_offset], Dict)
                            type_refs[tag_offset]["name"] = type_name
                        end
                    elseif offset_to_kind[tag_offset] == :enumerator
                        # Enumerator: store name
                        if haskey(type_refs, tag_offset) && isa(type_refs[tag_offset], Dict)
                            type_refs[tag_offset]["name"] = type_name
                        end
                    end
                end
            end
        end

        # Extract DW_AT_type for pointer/const/reference/enum/array/subroutine/typedef/template/inheritance types
        # Example: <9f7>   DW_AT_type        : <0x41>
        if contains(line, "DW_AT_type") && haskey(type_refs, "last_tag_offset")
            tag_offset = type_refs["last_tag_offset"]
            if haskey(offset_to_kind, tag_offset) && offset_to_kind[tag_offset] in [:pointer, :const, :reference, :qualifier, :enum, :array, :subroutine, :typedef, :template_type, :template_value, :inheritance]
                type_match = match(r"<(0x[^>]+)>", line)
                if !isnothing(type_match)
                    target_offset = String(type_match.captures[1])  # Convert SubString to String
                    if haskey(type_refs, tag_offset) && isa(type_refs[tag_offset], Dict)
                        # Pointer/const/reference/qualifier: target
                        if offset_to_kind[tag_offset] in [:pointer, :const, :reference, :qualifier]
                            type_refs[tag_offset]["target"] = target_offset
                        # Enum: underlying type
                        elseif offset_to_kind[tag_offset] == :enum
                            type_refs[tag_offset]["underlying_type"] = target_offset
                        # Array: element type
                        elseif offset_to_kind[tag_offset] == :array
                            type_refs[tag_offset]["element_type"] = target_offset
                        # Subroutine: return type
                        elseif offset_to_kind[tag_offset] == :subroutine
                            type_refs[tag_offset]["return_type"] = target_offset
                        # Typedef: target type
                        elseif offset_to_kind[tag_offset] == :typedef
                            type_refs[tag_offset]["target"] = target_offset
                        # Template type/value parameter: actual type
                        elseif offset_to_kind[tag_offset] in [:template_type, :template_value]
                            type_refs[tag_offset]["type"] = target_offset
                        # Inheritance: base class type
                        elseif offset_to_kind[tag_offset] == :inheritance
                            type_refs[tag_offset]["base_type"] = target_offset
                        end
                    end
                end
            end
        end

        # Inheritance attributes beyond the base type ref: the base subobject's
        # byte offset in the derived object (DW_AT_data_member_location — the
        # whole point of multiple inheritance; non-zero for every non-primary
        # base) and virtual-base marking (DW_AT_virtuality). Without the offset
        # every base was silently recorded at 0.
        if haskey(type_refs, "last_tag_offset")
            tag_offset = type_refs["last_tag_offset"]
            if haskey(offset_to_kind, tag_offset) && offset_to_kind[tag_offset] == :inheritance &&
               haskey(type_refs, tag_offset) && isa(type_refs[tag_offset], Dict)
                inh_info = type_refs[tag_offset]

                if contains(line, "DW_AT_data_member_location")
                    if contains(line, "byte block")
                        # Virtual base: the location is a DWARF EXPRESSION, not a
                        # constant — readelf renders it like
                        #   7 byte block: ... (DW_OP_dup; DW_OP_deref;
                        #     DW_OP_constu: 24; DW_OP_minus; DW_OP_deref; DW_OP_plus)
                        # i.e. "read the vptr, read the vbase-offset entry N bytes
                        # BELOW the vtable address point, add it to this". Record
                        # the vtable-relative position (negative); the static
                        # "offset" field stays 0 — there IS no static offset.
                        # (Without the byte-block guard the constant regex below
                        # matched the "7" of "7 byte block" — a bogus offset 7.)
                        #
                        # The constant has TWO spellings and both occur in the
                        # wild: clang emits DW_OP_constu N, gcc emits the
                        # single-byte DW_OP_lit<N> form for N <= 31. libstdc++
                        # is gcc-built and uses DW_OP_lit24, so matching only
                        # constu left the key unset — and an unset key reads as
                        # `nothing` in GeneratorCpp's _collect_upcasts!, which
                        # silently skipped the upcast. DWARFParser.jl carries
                        # the same pair of spellings; both parsers must agree.
                        expr_match = match(r"DW_OP_dup[;,].*DW_OP_deref[;,].*(?:DW_OP_constu:?\s*(0x[0-9a-fA-F]+|\d+)|DW_OP_lit(\d+))\s*[;,].*DW_OP_minus[;,].*DW_OP_deref[;,].*DW_OP_plus", line)
                        if !isnothing(expr_match)
                            val_str = expr_match.captures[1] !== nothing ?
                                      expr_match.captures[1] : expr_match.captures[2]
                            n = startswith(val_str, "0x") ?
                                parse(Int, val_str[3:end], base=16) :
                                parse(Int, val_str)
                            inh_info["vbase_vtable_offset"] = -n
                        end
                    else
                        loc_match = match(r"DW_AT_data_member_location\s*:\s*(0x[0-9a-fA-F]+|\d+)", line)
                        if !isnothing(loc_match)
                            val_str = loc_match.captures[1]
                            inh_info["offset"] = startswith(val_str, "0x") ?
                                parse(Int, val_str[3:end], base=16) :
                                parse(Int, val_str)
                        end
                    end
                end

                # Virtual base: offset is not a static layout fact (it lives in
                # the vtable) — consumers must reject, not trust "offset".
                if contains(line, "DW_AT_virtuality") &&
                   (contains(line, "virtual") || match(r"DW_AT_virtuality\s*:\s*(0x0?[12]|[12])\b", line) !== nothing)
                    inh_info["virtual"] = true
                end
            end
        end

        # Extract DW_AT_byte_size for enums, structs, classes, unions, and base types.
        # A base type named `complex` is both `_Complex float` (8) and
        # `_Complex double` (16); the name alone cannot tell them apart, so the
        # size is recorded and the stored name is rewritten once both are known.
        if contains(line, "DW_AT_byte_size") && haskey(type_refs, "last_tag_offset")
            tag_offset = type_refs["last_tag_offset"]
            if haskey(offset_to_kind, tag_offset) && offset_to_kind[tag_offset] == :base
                size_match = match(r":\s*(0x[0-9a-fA-F]+|\d+)", line)
                if !isnothing(size_match)
                    val_str = size_match.captures[1]
                    nbytes = startswith(val_str, "0x") ?
                             parse(Int, val_str[3:end], base=16) : parse(Int, val_str)
                    base_byte_size[tag_offset] = nbytes
                    if get(type_refs, tag_offset, "") == "complex"
                        type_refs[tag_offset] = _complex_base_name(nbytes)
                    end
                end
            elseif haskey(offset_to_kind, tag_offset) && offset_to_kind[tag_offset] in [:enum, :struct, :class, :union, :array]
                # Match value after colon. An array DIE carries a byte_size only
                # when its lanes do not fill it: a SIMD vector padded to a power
                # of two (`ext_vector_type(3)` of float is 16 bytes).
                size_match = match(r":\s*(0x[0-9a-fA-F]+|\d+)", line)
                if !isnothing(size_match)
                    val_str = size_match.captures[1]
                    if haskey(type_refs, tag_offset) && isa(type_refs[tag_offset], Dict)
                        if !startswith(val_str, "0x")
                            val = parse(Int, val_str)
                            type_refs[tag_offset]["byte_size"] = "0x" * string(val, base=16)
                        else
                            type_refs[tag_offset]["byte_size"] = val_str
                        end
                    end
                end
            end
        end

        # DW_AT_declaration on an enum DIE: an opaque declaration (`enum class E
        # : int;`), which has a size and no enumerators. An enum DEFINED with
        # none (`enum class byte : unsigned char {};`) has no such attribute,
        # and only that one gets an entry (see the enum definitions below).
        if contains(line, "DW_AT_declaration") && haskey(type_refs, "last_tag_offset")
            tag_offset = type_refs["last_tag_offset"]
            if get(offset_to_kind, tag_offset, nothing) === :enum &&
               isa(get(type_refs, tag_offset, nothing), Dict)
                type_refs[tag_offset]["declaration"] = true
            end
        end

        # DW_AT_calling_convention on a record DIE is clang's own answer to "is
        # this type trivial for the purposes of calls": 5 (DW_CC_pass_by_value)
        # travels in registers or on the stack like a C struct, 4
        # (DW_CC_pass_by_reference) travels as a pointer to a caller-owned
        # temporary. Readelf spells it `DW_AT_calling_convention: 5	(pass by
        # value)`. C records carry none. The same attribute on a subprogram means
        # something else, so only a record DIE records it.
        if contains(line, "DW_AT_calling_convention") && haskey(type_refs, "last_tag_offset")
            tag_offset = type_refs["last_tag_offset"]
            if get(offset_to_kind, tag_offset, nothing) in (:struct, :class) &&
               isa(get(type_refs, tag_offset, nothing), Dict)
                ccm = match(r"DW_AT_calling_convention\s*:?\s*(\d+)", line)
                ccm === nothing ||
                    (type_refs[tag_offset]["calling_convention"] = parse(Int, ccm.captures[1]))
            end
        end

        # DW_AT_alignment: an alignment the source asked for, `aligned(N)` on a
        # record and `_Alignas(N)` on a member. Clang also puts it on a member
        # whose type is an over-aligned typedef (the typedef itself carries
        # none), and emits it in DWARF 4 too. A record's alignment decides how a
        # hidden return buffer must be aligned (GeneratorC `_c_record_align`).
        # Natural alignment has no attribute: `long double` and vectors are
        # found from their types.
        if contains(line, "DW_AT_alignment") && haskey(type_refs, "last_tag_offset")
            tag_offset = type_refs["last_tag_offset"]
            if get(offset_to_kind, tag_offset, nothing) in (:struct, :class, :member) &&
               isa(get(type_refs, tag_offset, nothing), Dict)
                am = match(r"DW_AT_alignment\s*:\s*(0x[0-9a-fA-F]+|\d+)", line)
                if am !== nothing
                    v = String(am.captures[1])
                    type_refs[tag_offset]["alignment"] =
                        startswith(v, "0x") ? parse(Int, v[3:end], base=16) : parse(Int, v)
                end
            end
        end

        # DW_AT_GNU_vector: the array is a vector (`vector_size`, `__m128`),
        # aligned to its size where an array is aligned to its element.
        if contains(line, "DW_AT_GNU_vector") && haskey(type_refs, "last_tag_offset")
            tag_offset = type_refs["last_tag_offset"]
            if get(offset_to_kind, tag_offset, nothing) == :array &&
               isa(get(type_refs, tag_offset, nothing), Dict)
                type_refs[tag_offset]["vector"] = true
            end
        end

        # Extract DW_AT_const_value for enumerators and template value parameters
        if contains(line, "DW_AT_const_value") && haskey(type_refs, "last_tag_offset")
            tag_offset = type_refs["last_tag_offset"]
            if haskey(offset_to_kind, tag_offset) && offset_to_kind[tag_offset] in [:enumerator, :template_value]
                # Value can be decimal or hex (0x...)
                value_match = match(r":\s*(-?(?:0x[0-9a-fA-F]+|\d+))", line)
                if !isnothing(value_match)
                    if haskey(type_refs, tag_offset) && isa(type_refs[tag_offset], Dict)
                        val_str = value_match.captures[1]
                        val = if startswith(val_str, "0x") || startswith(val_str, "0X")
                            parse(Int128, val_str[3:end], base=16)
                        elseif startswith(val_str, "-0x") || startswith(val_str, "-0X")
                            -parse(Int128, val_str[4:end], base=16)
                        else
                            parse(Int128, val_str)
                        end
                        type_refs[tag_offset]["value"] = val
                    end
                end
            end
        end

        # Extract DW_AT_upper_bound for array subranges (DWARF 4 and earlier)
        if contains(line, "DW_AT_upper_bound") && haskey(type_refs, "last_tag_offset")
            tag_offset = type_refs["last_tag_offset"]
            if haskey(offset_to_kind, tag_offset) && offset_to_kind[tag_offset] == :subrange
                # Upper bound can be decimal or hex: readelf prints a constant
                # stored in four or eight bytes as `0x10000`, and read as
                # decimal that was 0, so an array of 65536 elements or more
                # had none (`_dwarf_count`).
                bound = _dwarf_count(line)
                bound_match = bound === nothing ? nothing : (captures = (string(bound),),)
                if !isnothing(bound_match)
                    if haskey(type_refs, tag_offset) && isa(type_refs[tag_offset], Dict)
                        # Upper bound is size-1, so actual size is upper_bound + 1
                        type_refs[tag_offset]["upper_bound"] = parse(Int, bound_match.captures[1])

                        # Add dimension to parent array
                        parent_offset = get(type_refs[tag_offset], "parent", nothing)
                        if !isnothing(parent_offset) && haskey(type_refs, parent_offset) &&
                           isa(type_refs[parent_offset], Dict) && haskey(type_refs[parent_offset], "dimensions")
                            size = parse(Int, bound_match.captures[1]) + 1  # Array[9] has upper_bound=8
                            push!(type_refs[parent_offset]["dimensions"], size)
                        end
                    end
                end
            end
        end

        # Extract DW_AT_count for array subranges (DWARF 5+, more common)
        if contains(line, "DW_AT_count") && haskey(type_refs, "last_tag_offset")
            tag_offset = type_refs["last_tag_offset"]
            if haskey(offset_to_kind, tag_offset) && offset_to_kind[tag_offset] == :subrange
                # Count is the actual array size, decimal or hex (`_dwarf_count`).
                count_value = _dwarf_count(line)
                if !isnothing(count_value)
                    if haskey(type_refs, tag_offset) && isa(type_refs[tag_offset], Dict)
                        # Count is the actual size
                        size = count_value
                        type_refs[tag_offset]["count"] = size

                        # Add dimension to parent array
                        parent_offset = get(type_refs[tag_offset], "parent", nothing)
                        if !isnothing(parent_offset) && haskey(type_refs, parent_offset) &&
                           isa(type_refs[parent_offset], Dict) && haskey(type_refs[parent_offset], "dimensions")
                            push!(type_refs[parent_offset]["dimensions"], size)
                        end
                    end
                end
            end
        end

        # Extract struct/class members (DW_TAG_member)
        # Example: <2><aa>: DW_TAG_member
        #          DW_AT_name: "x"
        #          DW_AT_type: <0xbd>
        #          DW_AT_data_member_location: 0x00
        if contains(line, "DW_TAG_member")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                member_offset = "0x" * offset_match.captures[1]
                type_refs[member_offset] = Dict{String,Any}(
                    "kind" => "member",
                    "name" => nothing,
                    "type" => nothing,
                    "offset" => nothing,
                    "parent" => parent_ctx(die_depth(line))  # Track which struct/class this belongs to
                )
                offset_to_kind[member_offset] = :member
                type_refs["_pending_member_offset"] = member_offset
            end
        end

        # Extract member attributes
        if haskey(type_refs, "last_tag_offset")
            tag_offset = type_refs["last_tag_offset"]
            if haskey(offset_to_kind, tag_offset) && offset_to_kind[tag_offset] == :member
                member_info = type_refs[tag_offset]

                # Member name
                if contains(line, "DW_AT_name")
                    name_match = match(r":\s*([^:]+)\s*$", line)
                    if !isnothing(name_match)
                        member_info["name"] = String(strip(name_match.captures[1]))
                    end
                end

                # Member type reference
                if contains(line, "DW_AT_type")
                    type_match = match(r"<(0x[^>]+)>", line)
                    if !isnothing(type_match)
                        member_info["type"] = String(type_match.captures[1])
                    end
                end

                # Member byte offset within struct
                if contains(line, "DW_AT_data_member_location")
                    # Match explicit attribute name and value
                    offset_match = match(r"DW_AT_data_member_location\s*:\s*(0x[0-9a-fA-F]+|\d+)", line)
                    if !isnothing(offset_match)
                        val_str = offset_match.captures[1]
                        # Normalize to hex string if decimal
                        if !startswith(val_str, "0x")
                            val = parse(Int, val_str)
                            member_info["offset"] = "0x" * string(val, base=16)
                        else
                            member_info["offset"] = val_str
                        end
                    end
                end

                # A member the compiler made (`DW_AT_artificial`): a vtable
                # pointer, every member of a coroutine's frame. Read by
                # `_compiler_made_record` only; no entry carries it.
                if contains(line, "DW_AT_artificial")
                    member_info["artificial"] = true
                end

                # Bitfield: DW_AT_bit_size (number of bits in bitfield member)
                if contains(line, "DW_AT_bit_size")
                    bit_size_match = match(r"DW_AT_bit_size\s*:\s*(\d+)", line)
                    if !isnothing(bit_size_match)
                        member_info["bit_size"] = parse(Int, bit_size_match.captures[1])
                    end
                end

                # Bitfield: DW_AT_data_bit_offset (DWARF 4+ — absolute bit offset from struct start)
                if contains(line, "DW_AT_data_bit_offset")
                    # Hex past 65535 (a bitfield 8 KiB into its record), like any
                    # constant readelf prints from four bytes (`_dwarf_count`).
                    dbo = _dwarf_count(line)
                    isnothing(dbo) || (member_info["data_bit_offset"] = dbo)
                end

                # Bitfield: DW_AT_bit_offset (DWARF 2/3 — offset from MSB of containing unit)
                if contains(line, "DW_AT_bit_offset") && !contains(line, "DW_AT_data_bit_offset")
                    bo_match = match(r"DW_AT_bit_offset\s*:\s*(\d+)", line)
                    if !isnothing(bo_match)
                        member_info["bit_offset_legacy"] = parse(Int, bo_match.captures[1])
                    end
                end

                # Member addition to parent is deferred to flush_pending_member()
                # which runs at the next DW_TAG_* boundary to ensure all attributes are collected.
            end

            # Extract enumerator attributes and add to parent enum
            if haskey(offset_to_kind, tag_offset) && offset_to_kind[tag_offset] == :enumerator
                enumerator_info = type_refs[tag_offset]

                # When we have all info, add to parent enum
                parent_offset = get(enumerator_info, "parent", nothing)
                if !isnothing(parent_offset) && haskey(type_refs, parent_offset) &&
                   isa(type_refs[parent_offset], Dict) && haskey(type_refs[parent_offset], "enumerators")
                    if !isnothing(enumerator_info["name"]) && !isnothing(enumerator_info["value"])
                        # Only add if we haven't already added this enumerator
                        existing_names = [e["name"] for e in type_refs[parent_offset]["enumerators"]]
                        if !(enumerator_info["name"] in existing_names)
                            push!(type_refs[parent_offset]["enumerators"], Dict(
                                "name" => enumerator_info["name"],
                                "value" => enumerator_info["value"]
                            ))
                        end
                    end
                end
            end
        end
    end

    # Flush any remaining pending member after the last line
    flush_pending_member()
    # record offset => the files its members are defined in (`_MemberDefScan`)
    member_def_files_of_record = _member_definition_files(member_def_scan)

    # Debug: Show type refs collected
    base_count = count(k -> haskey(offset_to_kind, k) && offset_to_kind[k] == :base && isa(type_refs[k], String), keys(type_refs))
    pointer_count = count(k -> haskey(offset_to_kind, k) && offset_to_kind[k] == :pointer, keys(type_refs))
    struct_count = count(k -> haskey(offset_to_kind, k) && offset_to_kind[k] == :struct && isa(type_refs[k], Dict), keys(type_refs))
    class_count = count(k -> haskey(offset_to_kind, k) && offset_to_kind[k] == :class && isa(type_refs[k], Dict), keys(type_refs))
    enum_count = count(k -> haskey(offset_to_kind, k) && offset_to_kind[k] == :enum && isa(type_refs[k], Dict), keys(type_refs))
    array_count = count(k -> haskey(offset_to_kind, k) && offset_to_kind[k] == :array && isa(type_refs[k], Dict), keys(type_refs))
    subroutine_count = count(k -> haskey(offset_to_kind, k) && offset_to_kind[k] == :subroutine && isa(type_refs[k], Dict), keys(type_refs))

    # Count total members/enumerators extracted
    total_members = 0
    total_enumerators = 0
    for (k, v) in type_refs
        if isa(v, Dict)
            if haskey(v, "members")
                total_members += length(v["members"])
            end
            if haskey(v, "enumerators")
                total_enumerators += length(v["enumerators"])
            end
        end
    end

    # Every pass below that can let one DIE win over another walks the DIEs in
    # dump order, never in `type_refs`' own order: that is the hash order of the
    # offset strings, which changes with the Julia release and with every shift
    # of the offsets. See `_die_order`.
    pass1_order = _die_order(type_refs)

    # Propagate typedef names to anonymous structs, unions, and enums
    # C-style code often defines structs as: typedef struct { ... } Name;
    # `typedef struct { … } A, B;` gives the struct the first name declared.
    for offset in pass1_order
        type_info = type_refs[offset]
        if isa(type_info, Dict) && get(type_info, "kind", "") == "typedef"
            typedef_name = get(type_info, "name", "")
            target_ref = get(type_info, "target", nothing)
            if !isempty(typedef_name) && !isnothing(target_ref) && haskey(type_refs, target_ref)
                target_info = type_refs[target_ref]
                if isa(target_info, Dict)
                    target_kind = get(target_info, "kind", "")
                    target_name = get(target_info, "name", "")
                    if target_kind in ["struct", "class", "union", "enum"] && 
                       (isempty(target_name) || startswith(target_name, "unknown_"))
                        target_info["name"] = typedef_name
                    end
                end
            end
        end
    end

    # Name anonymous aggregates after the member that embeds them.
    #
    # Both `union { ... } u;` and a C11 anonymous `union { ... };` produce an
    # aggregate DIE with no DW_AT_name. Such a DIE was dropped outright (the
    # struct_defs export filters `unknown_union`/`unknown_struct`) and the
    # member embedding it resolved to "unknown"/Any, so the WHOLE enclosing
    # struct degraded to an opaque byte blob even though DWARF carries the
    # complete member tree — toml_datum_t came out as 40 bytes with zero named
    # fields (2026-08-01). Naming them `<parent>_<member>` turns them into
    # ordinary named types the rest of the pipeline already knows how to carry.
    #
    # A nameless C11 member also gets a synthetic FIELD name (`_anonN`) so it
    # survives `flush_pending_member`, and is flagged `anonymous_member` — its
    # members are injected into the parent's namespace by C, which is what lets
    # the generator forward `parent.x` to the embedded aggregate.
    #
    # Parent-first and iterated to a fixed point, so a nested anonymous
    # aggregate inherits its parent's already-synthesized name.
    _anon_agg_names = Set(["", "unknown", "unknown_struct", "unknown_class", "unknown_union"])
    _named_ok(n) = isa(n, String) && !(n in _anon_agg_names)
    _is_anon_agg(ti) = isa(ti, Dict) &&
        get(ti, "kind", "") in ["struct", "class", "union"] &&
        !_named_ok(get(ti, "name", ""))

    taken_type_names = Set{String}()
    for (_, ti) in type_refs
        if isa(ti, Dict) && get(ti, "kind", "") in ["struct", "class", "union", "enum"]
            n = get(ti, "name", "")
            _named_ok(n) && push!(taken_type_names, n)
        end
    end
    # Synthetic names must already be in the form the C generator's
    # `_sanitize_c_type_name` would produce — it collapses `_+` to `_`, so a
    # raw `Parent` + `_` + `_anon1` would be REWRITTEN to `Parent_anon1` at
    # emission while the dependency graph still keyed on the unsanitized
    # spelling. The edge then missed, the topological sort emitted the parent
    # BEFORE the type it embeds, and the parent fell back to a byte blob.
    function synth_type_name(parent::AbstractString, suffix::AbstractString)
        s = replace(string(parent) * "_" * string(suffix), r"[^A-Za-z0-9_]" => "_")
        s = replace(s, r"_+" => "_")
        return String(rstrip(s, '_'))
    end
    function claim_type_name!(base::String)
        cand = base
        i = 2
        while cand in taken_type_names
            cand = "$(base)_$(i)"
            i += 1
        end
        push!(taken_type_names, cand)
        return cand
    end

    # Every CU that includes the header declares the same anonymous aggregate
    # again, and each gets its own DIE — mpack_tag_t's union appeared in six,
    # which without this minted mpack_tag_t_v through _v_6, five of them dead
    # types in the wrapper. Structurally identical aggregates under the same
    # parent name are the same C type, so they share one name.
    function agg_signature(ti)
        parts = String[string(get(ti, "kind", ""), "|", get(ti, "byte_size", "?"))]
        for m in get(ti, "members", [])
            push!(parts, string(get(m, "name", "?"), "@", get(m, "offset", "?"),
                                ":", get(m, "bit_size", "")))
        end
        return join(parts, ",")
    end
    claimed_by_sig = Dict{String,String}()

    for _round in 1:16
        progressed = false
        # Dump order: the synthetic names and their collision suffixes depend
        # on which parent claims a name first. Sorting the offset STRINGS was
        # stable for one dump, but not across an upstream edit: "0xff00" sorts
        # after "0x10000", so an offset gaining a digit reordered two parents.
        for parent_off in pass1_order
            ti = type_refs[parent_off]
            (isa(ti, Dict) && haskey(ti, "members")) || continue
            pname = get(ti, "name", "")
            _named_ok(pname) || continue          # parent still anonymous — wait a round
            anon_idx = 0
            # The names the record's own members have: a made-up `_anonN` takes
            # a name beside them (C lets a member be called `_anon1`, and two
            # members of one name gave one offset for both).
            real_members = Set{String}()
            for mm in ti["members"]
                n = get(mm, "name", nothing)
                (n isa AbstractString && get(mm, "anonymous_member", false) != true) && push!(real_members, String(n))
            end
            for m in ti["members"]
                mname = get(m, "name", nothing)
                isnothing(mname) && (anon_idx += 1)
                tref = get(m, "type", nothing)
                isnothing(tref) && continue
                child = get(type_refs, tref, nothing)
                _is_anon_agg(child) || continue
                # Field name vs TYPE name suffix: a C11 anonymous member gets the
                # field `_anonN` but the type `Parent_anonN` — one leading
                # underscore, because the sanitizer would collapse two anyway.
                suffix = if isnothing(mname)
                    mname = "_anon$(anon_idx)"
                    while mname in real_members
                        mname *= "_"
                    end
                    m["name"] = mname
                    m["anonymous_member"] = true
                    "anon$(anon_idx)"
                else
                    string(mname)
                end
                # A parent that names a closure by its file is named without the
                # directory, but two parents stay two (`sigkey`).
                base = synth_type_name(_without_directories(pname), suffix)
                sigkey = synth_type_name(pname, suffix) * "\0" * agg_signature(child)
                child["name"] = get!(claimed_by_sig, sigkey) do
                    claim_type_name!(base)
                end
                child["anonymous"] = true
                # The type is reachable only through this parent, so the
                # parent's provenance is its own (see `drops_type`).
                child["anon_parent"] = parent_off
                progressed = true
            end
        end
        progressed || break
    end

    # Members that stayed nameless are not anonymous aggregates (unnamed
    # bitfield padding, `int : 3;`). They were dropped before this pass existed
    # and are dropped here — a member with no name and no embedded type has
    # nothing to expose.
    for (_, ti) in type_refs
        if isa(ti, Dict) && haskey(ti, "members")
            filter!(m -> !isnothing(get(m, "name", nothing)), ti["members"])
        end
    end

    # Types collected from DWARF

    # Before any name is read: two types that share a bare name get their
    # scoped names (`_scope_shared_names!`).
    shared_names = _scope_shared_names!(type_refs; toolchain = ti -> _dropped_by_provenance(ti, type_refs))
    if !isempty(shared_names)
        scoped_names = sort!(reduce(vcat, values(shared_names)))
        println("  metadata: $(length(scoped_names)) type(s) share a name with a different type in another scope ",
                "and are named with their scope: ", join(first(scoped_names, 6), ", "),
                length(scoped_names) > 6 ? ", …" : "")
    end

    # Collect all struct/class/enum names for type resolution
    struct_names = Set{String}()
    enum_names = Set{String}()

    for (offset, type_info) in type_refs
        if isa(type_info, Dict)
            kind = get(type_info, "kind", "")
            name = get(type_info, "name", "")

            # Unions belong here too: a union-typed member used to resolve to
            # "unknown" and land in the wrapper as `Any`, dropping it from the
            # enclosing struct entirely.
            if kind in ["struct", "class", "union"] && _named_ok(name)
                push!(struct_names, name)
            elseif kind == "enum" && !isempty(name) && name != "unknown" && name != "unknown_enum"
                push!(enum_names, name)
            end
        end
    end

    # Helper function to resolve type references (follows pointer/const/reference chains)
    function resolve_type(type_ref::String, type_refs::Dict, visited::Set{String}=Set{String}())::String
        # Avoid infinite loops
        if type_ref in visited
            return "unknown"
        end
        push!(visited, type_ref)

        if !haskey(type_refs, type_ref)
            # Type not found in our table - likely a forward reference or external type
            return "unknown"
        end

        type_info = type_refs[type_ref]

        # Base type - just return the name
        if isa(type_info, String)
            return type_info
        end

        # Pointer/const/reference/enum/array/subroutine type - follow the chain
        if isa(type_info, Dict)
            kind = get(type_info, "kind", nothing)

            # Struct, class or union - return the name. Unions were missing
            # here, so EVERY union-typed member (named or anonymous) resolved
            # to "unknown" and was typed `Any` by the caller.
            if kind in ["struct", "class", "union"]
                return get(type_info, "name", "unknown")
            end

            # Enum - return the name
            if kind == "enum"
                return get(type_info, "name", "unknown_enum")
            end

            # Array - return element_type[size] or element_type[size1][size2]...
            if kind == "array"
                element_type_ref = get(type_info, "element_type", nothing)
                dimensions = get(type_info, "dimensions", [])

                if !isnothing(element_type_ref)
                    element_type = resolve_type(element_type_ref, type_refs, visited)
                    if !isempty(dimensions)
                        # Build array notation: type[size1][size2]...
                        dim_str = join(["[$d]" for d in dimensions], "")
                        return element_type * dim_str
                    else
                        # No dimensions specified (incomplete DWARF)
                        return element_type * "[]"
                    end
                end
                return "unknown[]"
            end

            # Subroutine (function pointer) - return detailed signature with parameters
            if kind == "subroutine"
                return_type_ref = get(type_info, "return_type", nothing)
                param_refs = get(type_info, "parameters", [])

                # Each branch gets its own copy of `visited`, which guards one
                # chain against cycles: shared, the second `int` of `int (*)(int,
                # int)` was a cycle, and resolved to "unknown".
                ret_type_str = if !isnothing(return_type_ref)
                    resolve_type(return_type_ref, type_refs, copy(visited))
                else
                    "void"
                end

                # Parameter type refs, in dump order (collected in pass 1)
                param_type_strs = String[]
                for param_ref in param_refs
                    push!(param_type_strs, resolve_type(param_ref, type_refs, copy(visited)))
                end
                get(type_info, "variadic", false) == true && push!(param_type_strs, "...")

                # Build signature: function_ptr(return_type; param1, param2, ...)
                # Using semicolon to separate return from params for easier parsing
                if isempty(param_type_strs)
                    return "function_ptr($ret_type_str)"
                else
                    param_list = join(param_type_strs, ", ")
                    return "function_ptr($ret_type_str; $param_list)"
                end
            end

            # Typedef - special handling for well-known types
            if kind == "typedef"
                typedef_name = get(type_info, "name", "")

                # Preserve well-known typedefs that have portable Julia mappings
                # These should NOT be resolved to their underlying type
                well_known_typedefs = [
                    "size_t", "ssize_t", "ptrdiff_t",
                    "intptr_t", "uintptr_t",
                    "int8_t", "int16_t", "int32_t", "int64_t",
                    "uint8_t", "uint16_t", "uint32_t", "uint64_t",
                    "wchar_t", "char16_t", "char32_t"
                ]

                if typedef_name in well_known_typedefs
                    # Preserve the typedef name for portable mapping
                    return typedef_name
                end

                # For other typedefs, resolve to underlying type
                target_ref = get(type_info, "target", nothing)
                if !isnothing(target_ref)
                    resolved_target = resolve_type(target_ref, type_refs, visited)
                    if resolved_target == "unknown_struct" && !isempty(typedef_name)
                        # If the target is an anonymous struct, use the typedef name instead
                        return typedef_name
                    end
                    return resolved_target
                else
                    # A typedef with no DW_AT_type names `void`, as a pointer
                    # or qualifier DIE with none points at or qualifies it
                    # (below): `typedef void nothing;`, an alias template of
                    # `void`, `std::void_t<…>`, and the SFINAE return
                    # `enable_if<cond, void>::type`. Answered with its own
                    # name, a `void` function read as returning an unknown
                    # record called `type` (77 of Boost.Multiprecision's).
                    return "void"
                end
            end

            target = get(type_info, "target", nothing)

            # restrict / volatile / _Atomic: transparent. The qualifier carries no
            # ABI information, and spelling it into the type string would hand every
            # downstream mapper a prefix only some of them strip. A qualifier DIE
            # with no DW_AT_type qualifies `void` (`volatile void *`), exactly as a
            # pointer DIE with none points at it.
            if kind in ("restrict", "volatile", "atomic")
                return isnothing(target) ? "void" : resolve_type(target, type_refs, visited)
            end

            if isnothing(target)
                # A DIE with no DW_AT_type points at, or qualifies, `void`. clang
                # writes `const void *` as a pointer to a const_type with no type,
                # so that const is `const void`, spelled like every other `const T`
                # (the mappers strip the qualifier and see `void*`). llama.cpp's
                # tables had 1257 `unknown*` parameters from this one case. A
                # reference to nothing cannot be written in C or C++.
                kind == "pointer" && return "void*"
                kind == "const" && return "const void"
                return "unknown"
            end

            # Recursively resolve the target type
            target_type = resolve_type(target, type_refs, visited)

            # Build the full type string
            if kind == "pointer"
                return target_type * "*"
            elseif kind == "const"
                return "const " * target_type
            elseif kind == "reference"
                return target_type * "&"
            elseif kind == "rvalue_reference"
                return target_type * "&&"
            end
        end

        return "unknown"
    end

    # Second pass: Extract function return types and parameters
    current_function_offset = nothing
    current_function_name = nothing
    current_function_linkage = nothing
    current_function_level = nothing
    function_processed = false  # State flag: true once we leave function's own level
    params_for_this_function = []  # Collect parameters for current function

    # Track formal parameters (similar to struct members)
    current_param_offset = nothing
    current_param_level = nothing  # depth of the open DW_TAG_formal_parameter DIE

    # Handle to the parameter dict most recently pushed, live only for the
    # remainder of that parameter's own DIE. A parameter is pushed as soon as its
    # DW_AT_type is seen, but clang emits DW_AT_artificial AFTER the type, so the
    # receiver flag arrives once the parameter context has already been closed —
    # and it must stay closed, because an unnamed parameter holding its context
    # open past its own terminator is exactly the phantom-parameter leak fixed
    # 2026-07-26. Cleared on every DW_TAG_ line so it can never reach another DIE.
    pending_param_dict = nothing

    # DIE-tree arity witness: how many DW_TAG_formal_parameter children the
    # subprogram DIE actually has, counted straight off the readelf tree depth
    # and independent of whether name/type extraction succeeded for each one.
    # Compared against the extracted list by check_param_arity! below — a
    # disagreement means the emitted ccall signature does not match the DIE
    # tree, which is a silent wrong-call bug, so it fails loudly.
    formal_params_in_die = 0
    die_param_counts = Dict{String,Int}()  # function key => DIE-tree arity

    # `DW_AT_object_pointer` exists only on a definition DIE of an instance
    # method. A declaration of the same method does not carry it, so absence
    # there must NOT be read as "static" — that would strip `this` from every
    # out-of-line method. A definition with code and no object pointer is a
    # static member (or a free function). Recorded only from such a definition.
    current_fn_is_declaration = false
    current_fn_has_code = false
    current_fn_saw_object_pointer = false
    # `DW_AT_inline` marks the abstract definition of an inline method. It has
    # the signature and (for an instance method) `DW_AT_object_pointer`, but no
    # `low_pc` — the concrete copy carries the code and only
    # `DW_AT_abstract_origin`. Recording "no object pointer" from that concrete
    # copy would mark every inline instance method static.
    current_fn_is_inline = false
    current_fn_is_concrete = false
    # A declaration DIE's own facts, read by the inline-constructor plan
    # (`_inline_constructor_plan`): `DW_AT_artificial` (an implicit member),
    # `DW_AT_deleted`, and `DW_AT_accessibility` as written; absent, the
    # record's default applies (private in a `class`, public in a `struct`),
    # which `_record_declared_constructors!` fills in from the record's kind.
    current_fn_is_artificial = false
    current_fn_is_deleted = false
    current_fn_accessibility = nothing
    current_fn_is_virtual = false
    # ...and for a virtual member: whether it is pure (`DW_AT_virtuality: 2`)
    # and its slot in the declaring class's vtable
    # (`DW_AT_vtable_elem_location`), which is all that reaches a pure
    # virtual: it has no definition, so no symbol (`_vtable_only_plan`).
    current_fn_is_pure = false
    current_fn_vtable_slot = nothing
    declaration_facts = Dict{String,Dict{String,Any}}()
    # The DIE's own `DW_AT_linkage_name`, before `DW_AT_specification` replaces
    # it with the declaration's. Clang gives each emitted constructor and
    # destructor VARIANT a definition DIE of its own, named for the variant
    # (`C1`, `C2`, `D0`, `D1`, `D2`) and specifying the one declaration, whose
    # name is the unified `C4`/`D4`. The base-object variants (`C2`, `D2`) of a
    # class with a virtual base take one parameter more than the declaration
    # has, the VTT, right after `this`; no other variant does.
    current_function_own_linkage = nothing
    # variant symbol => (key, params, count), and declaration key => its
    # parameter count: read after the walk, where a variant with one parameter
    # more than its declaration gets an entry of its own and the unified key
    # keeps the declared list.
    variant_definitions = Dict{String,Any}()
    declared_param_counts = Dict{String,Int}()
    # Keys whose parameters came from a DEFINITION (named, `this` included). A
    # declaration of the same key that is read afterwards (a later unit's, or
    # the class's own when it follows the definition) has unnamed parameters
    # and must not replace them.
    definition_params = Set{String}()

    # subprogram DIE offset => its DW_AT_linkage_name, so a definition DIE can be
    # resolved back to the declaration that owns the mangled name via
    # DW_AT_specification (see the handler below). It is filled before the
    # walk (below): a declaration usually precedes its out-of-line definition
    # in a unit, but not always.
    (; linkage_by_offset, file_local) = _subprogram_linkages(output)

    # The key the open function is recorded under: its linkage name, else (C)
    # its name. `nothing` for a function only its own file can call
    # (`file_local`): it is walked like any other, since what is nested in it
    # is read, and recorded nowhere.
    open_function_key() = current_function_offset in file_local ? nothing :
                          something(current_function_linkage, current_function_name, Some(nothing))

    # NEW: Track global variables
    current_variable_offset = nothing
    # A static data member's in-class declaration as DWARF 4 writes it: a
    # `DW_TAG_member` with `DW_AT_external` (DWARF 5 writes a
    # `DW_TAG_variable`, which the variable handler reads). Filed under its
    # offset only once `DW_AT_external` shows it is not a field, for the
    # definition DIE that names it through `DW_AT_specification`.
    current_static_member = nothing
    static_member_decls = Dict{String,Dict{String,Any}}()

    last_seen_level = nothing  # Track last level for attribute lines

    # Attach collected parameters to the function entry and close the function
    # context. Runs when the subprogram DIE closes (a sibling or shallower DIE
    # arrives, or the dump ends) rather than whenever the next subprogram
    # happens to appear, so a parameter list can never be mutated after it has
    # been recorded.
    function finalize_current_function!()
        isnothing(current_function_offset) && return
        function_key = open_function_key()

        if !isnothing(function_key)
            # Snapshot: `params_for_this_function` is rebound per function, but
            # storing the live array made every later push retro-mutate an
            # already-finished function (that is how a struct member landed on
            # free_opaque as a phantom second parameter).
            params = copy(params_for_this_function)

            # What the post-pass needs to tell a base-object variant's VTT
            # from a declared parameter (`variant_definitions`): how many
            # parameters the declaration has, and each variant's own list.
            if current_fn_is_declaration
                declared_param_counts[function_key] = formal_params_in_die
            elseif current_function_own_linkage !== nothing && current_function_own_linkage != function_key
                variant_definitions[current_function_own_linkage] =
                    (key = function_key, params = params, count = formal_params_in_die)
            end

            die_param_counts[function_key] = max(get(die_param_counts, function_key, 0), formal_params_in_die)

            if !haskey(return_types, function_key)
                # No DW_AT_type at the function's own level = void return
                prev_noexcept = false
                if haskey(type_refs, current_function_offset) && isa(type_refs[current_function_offset], Dict)
                    prev_noexcept = get(type_refs[current_function_offset], "is_noexcept", false)
                end
                return_types[function_key] = Dict(
                    "c_type" => "void",
                    "julia_type" => "Cvoid",
                    "size" => 0,
                    "is_noexcept" => prev_noexcept,
                    "parameters" => params
                )
            elseif (!isempty(params) || isempty(get(return_types[function_key], "parameters", []))) &&
                   !(current_fn_is_declaration && function_key in definition_params)
                # A declaration-only DIE (unnamed parameters, nothing extracted)
                # must not clobber parameters already recovered from the
                # definition DIE, whichever of the two is read first.
                return_types[function_key]["parameters"] = params
            end
            (!current_fn_is_declaration && !current_fn_is_concrete && !isempty(params)) &&
                push!(definition_params, function_key)

            # Definition only. A later declaration of the same key must not
            # erase the answer, and a declaration must not invent `false`.
            # An inline method's abstract DIE (`DW_AT_inline`, no low_pc) is
            # that definition; the concrete `DW_AT_abstract_origin` copy is not.
            if !current_fn_is_declaration && !current_fn_is_concrete &&
               (current_fn_has_code || current_fn_saw_object_pointer || current_fn_is_inline)
                return_types[function_key]["has_object_pointer"] = current_fn_saw_object_pointer
            end

            # The in-class declaration's facts. A definition DIE says nothing
            # here. A member can have several declaration DIEs, one per copy of
            # its class in the dump, and one the compiler made for a call site
            # states nothing (`_restore_member_access!`): what any of them
            # states stands, in either order (`_merge_declaration_facts`).
            if current_fn_is_declaration
                declaration_facts[function_key] = _merge_declaration_facts(
                    get(declaration_facts, function_key, nothing), Dict{String,Any}(
                    "artificial" => current_fn_is_artificial,
                    "deleted" => current_fn_is_deleted,
                    "accessibility" => current_fn_accessibility,
                    "virtual" => current_fn_is_virtual,
                    "pure" => current_fn_is_pure,
                    "vtable_slot" => current_fn_vtable_slot))
            end
        end

        current_function_offset = nothing
        current_fn_is_declaration = false
        current_fn_has_code = false
        current_fn_saw_object_pointer = false
        current_fn_is_inline = false
        current_fn_is_concrete = false
        current_fn_is_artificial = false
        current_fn_is_deleted = false
        current_fn_accessibility = nothing
        current_fn_is_virtual = false
        current_fn_is_pure = false
        current_fn_vtable_slot = nothing
        current_function_name = nothing
        current_function_linkage = nothing
        current_function_own_linkage = nothing
        current_function_level = nothing
        function_processed = false
        params_for_this_function = []
        formal_params_in_die = 0
    end

    # The functions a nested subprogram DIE interrupted, innermost last. A
    # function's subtree can hold another subprogram: the `operator()` of a
    # lambda's closure class, a local class's member. The nested one is read
    # as a function of its own, and when its DIE closes the enclosing one is
    # open again, with everything it had collected. Where in the subtree the
    # nested DIE sits is the compiler's choice: clang 21 and 22 write a local
    # type that is a template argument (a lambda handed to `std::thread`, a
    # local class in `Holder<Local>`) in FRONT of the function's formal
    # parameters, clang 23 after them. With one function open at a time the
    # nested subprogram ended the enclosing one, the parameters that followed
    # belonged to nothing, and the function was described from its demangled
    # name (`parameters_source: inferred`, `arg1`, the demangler's spelling of
    # each type), on those compilers only (CI's LLVM 22 cells, 2026-12-03).
    enclosing_functions = Any[]
    function suspend_current_function!()
        push!(enclosing_functions, (
            offset = current_function_offset, name = current_function_name,
            linkage = current_function_linkage, own_linkage = current_function_own_linkage,
            level = current_function_level, parent = current_function_parent,
            processed = function_processed, params = params_for_this_function,
            formal_params = formal_params_in_die,
            is_declaration = current_fn_is_declaration, has_code = current_fn_has_code,
            saw_object_pointer = current_fn_saw_object_pointer,
            is_inline = current_fn_is_inline, is_concrete = current_fn_is_concrete,
            is_artificial = current_fn_is_artificial, is_deleted = current_fn_is_deleted,
            accessibility = current_fn_accessibility, is_virtual = current_fn_is_virtual,
            is_pure = current_fn_is_pure, vtable_slot = current_fn_vtable_slot))
        return nothing
    end
    function resume_enclosing_function!()
        f = pop!(enclosing_functions)
        current_function_offset = f.offset
        current_function_name = f.name
        current_function_linkage = f.linkage
        current_function_own_linkage = f.own_linkage
        current_function_level = f.level
        current_function_parent = f.parent
        function_processed = f.processed
        params_for_this_function = f.params
        formal_params_in_die = f.formal_params
        current_fn_is_declaration = f.is_declaration
        current_fn_has_code = f.has_code
        current_fn_saw_object_pointer = f.saw_object_pointer
        current_fn_is_inline = f.is_inline
        current_fn_is_concrete = f.is_concrete
        current_fn_is_artificial = f.is_artificial
        current_fn_is_deleted = f.is_deleted
        current_fn_accessibility = f.accessibility
        current_fn_is_virtual = f.is_virtual
        current_fn_is_pure = f.is_pure
        current_fn_vtable_slot = f.vtable_slot
        return nothing
    end

    # The DIE open at each depth, as (offset, tag): a subprogram's parent is the
    # one a level up. Read for one fact, the record a destructor is declared in
    # (`destructor_of`, keyed by the record's DIE offset), which the record loop
    # below files under the record's name for `record_abi` (`string_layout`).
    die_at_depth = Dict{Int,Tuple{String,String}}()
    current_function_parent = nothing
    destructor_of = Dict{String,String}()
    # ...and the constructors declared in it (`constructors_of`, every `C4`/`C1`/
    # `C2` linkage, ABI-tagged or not: `_structor_marker`), for the one
    # `std::string` building from a `const char*` and a length
    # (`_string_constructor`, 2026-11-15).
    constructors_of = Dict{String,Vector{String}}()
    # ...and every member function declared in it (`methods_of`), for the
    # inline-method plan (`_inline_method_plan`), which tells a constructor or
    # destructor from a method by the demangled name, not here.
    methods_of = Dict{String,Vector{String}}()

    for line in _dump_lines(output)
        line = strip(line)

        # Extract nesting level from DWARF format: <level><offset>
        # Tags have: <level><offset>: ...
        # Attributes have: <offset>   DW_AT_...
        level_match = match(r"^\s*<(\d+)><", line)
        if !isnothing(level_match)
            last_seen_level = parse(Int, level_match.captures[1])
            dm = match(r"^<(\d+)><([0-9a-fA-F]+)>: Abbrev Number: \d+ \((DW_TAG_\w+)\)", line)
            if dm !== nothing
                d = parse(Int, dm.captures[1])
                die_at_depth[d] = ("0x" * dm.captures[2], String(dm.captures[3]))
                for k in collect(keys(die_at_depth))
                    k > d && delete!(die_at_depth, k)
                end
            end
        end
        # Use last seen level for attributes (which don't have level prefix)
        current_level = last_seen_level

        # Close DIE contexts this line has left behind.
        #
        # readelf prints a depth on every DIE header, including the
        # `Abbrev Number: 0` sibling-list terminators, so a header at depth L
        # ends every DIE at depth >= L. Without this the flat context scalars
        # stayed live long after their DIE closed: `current_param_offset`
        # survived the end of its DW_TAG_formal_parameter and vacuumed up the
        # DW_AT_name/DW_AT_type of an unrelated DIE later in the CU. In
        # c_abomination the unnamed parameter of the `InnerFunc`
        # DW_TAG_subroutine_type stayed open across the struct that follows
        # it, swallowed `SelfReferential`'s first member, and pushed
        # ("next", SelfReferential*) onto the still-aliased parameter array of
        # the last subprogram — free_opaque got a phantom second argument and
        # a two-argument ccall. Same shape as the nested-type member
        # mis-attribution fixed in pass 1 (context_by_depth above).
        if !isnothing(level_match)
            die_level = last_seen_level
            if !isnothing(current_param_level) && die_level <= current_param_level
                current_param_offset = nothing
                current_param_level = nothing
            end
            # A function this header closes, and then each enclosing function
            # it closes too. One it does not close is open again: this header
            # is in its subtree (`enclosing_functions`).
            while !isnothing(current_function_level) && die_level <= current_function_level
                finalize_current_function!()
                isempty(enclosing_functions) || resume_enclosing_function!()
            end
        end

        # Generic context reset for major tags to prevent leakage
        if contains(line, "DW_TAG_") && !contains(line, "DW_TAG_variable") && 
           !contains(line, "DW_TAG_subprogram") && !contains(line, "DW_TAG_formal_parameter") &&
           !contains(line, "DW_TAG_unspecified_parameters")
            # If we hit a tag we don't explicitly handle as a "child" container in this pass
            # we should reset the variable context.
            # Base types, const types, etc. are handled in Pass 1, but we see them here too.
            current_variable_offset = nothing
        end

        # Detect when we've left the function's own level (entered child tags).
        # The function's own attributes are done, so a missing DW_AT_type means
        # a void return. Parameters are attached by finalize_current_function!
        # when the DIE closes, not here.
        if !isnothing(current_function_offset) && !isnothing(current_level) && !isnothing(current_function_level)
            if current_level > current_function_level && !function_processed
                function_key = open_function_key()
                if !isnothing(function_key) && !haskey(return_types, function_key)
                    return_types[function_key] = Dict(
                        "c_type" => "void",
                        "julia_type" => "Cvoid",
                        "size" => 0,
                        "parameters" => []
                    )
                end
                function_processed = true
            end
        end

        # A new DIE ends the previous parameter's attribute run — see
        # `pending_param_dict`. Must precede every DW_TAG_ handler below.
        if contains(line, "DW_TAG_")
            pending_param_dict = nothing
        elseif contains(line, "DW_AT_artificial") && !isnothing(pending_param_dict)
            # DW_AT_artificial seen AFTER DW_AT_type (clang's order): the parameter
            # is already pushed, so patch it. Only a position-0 parameter still
            # carrying its synthesized name is renamed — a programmer-named
            # parameter keeps its name, and a non-receiver artificial parameter
            # (e.g. a lambda's captured-frame slot) is never at position 0 of a
            # method, so it keeps argN.
            if get(pending_param_dict, "position", -1) == 0 &&
               startswith(String(get(pending_param_dict, "name", "")), "arg")
                pending_param_dict["name"] = "this"
            end
            pending_param_dict = nothing
        end

        # Detect function start (DW_TAG_subprogram)
        if contains(line, "DW_TAG_subprogram")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                # A function still open here was not closed by this header's
                # depth, so this subprogram is inside it (a local class's
                # member, a lambda's `operator()`). The enclosing function is
                # set aside, never ended: its formal parameters may come after
                # this DIE (`enclosing_functions`).
                isnothing(current_function_offset) || suspend_current_function!()

                current_function_offset = "0x" * offset_match.captures[1]
                current_function_level = current_level
                current_function_parent = current_level === nothing ? nothing :
                                          get(die_at_depth, current_level - 1, nothing)
                current_function_name = nothing
                current_function_linkage = nothing
                current_function_own_linkage = nothing
                function_processed = false  # Reset flag for new function
                params_for_this_function = []  # Reset for the new function
                formal_params_in_die = 0
                current_fn_is_declaration = false
                current_fn_has_code = false
                current_fn_saw_object_pointer = false
                current_fn_is_inline = false
                current_fn_is_concrete = false
                current_fn_is_artificial = false
                current_fn_is_deleted = false
                current_fn_accessibility = nothing
                current_fn_is_virtual = false
                current_fn_is_pure = false
                current_fn_vtable_slot = nothing

                # RESET VARIABLE CONTEXT to prevent leakage
                current_variable_offset = nothing
            end
        end
        
        # NEW: Detect global variable (DW_TAG_variable)
        # Its parent DIE (`die_at_depth` one level up) is where it was declared:
        # a namespace or a record gives its scope (`_scope_of`), a record makes
        # it a static data member, the unit is the global scope.
        contains(line, "DW_TAG_") && (current_static_member = nothing)
        if contains(line, "DW_TAG_variable") || contains(line, "DW_TAG_member")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                var_offset = "0x" * offset_match.captures[1]
                var_parent = isnothing(current_level) ? nothing : get(die_at_depth, current_level - 1, nothing)
                var_info = Dict{String,Any}(
                    "kind" => "variable",
                    "name" => nothing,
                    "type" => nothing,
                    "external" => false,
                    "declaration" => false,
                    "parent" => var_parent === nothing ? nothing : var_parent[1],
                    "parent_tag" => var_parent === nothing ? nothing : var_parent[2]
                )
                if contains(line, "DW_TAG_member")
                    current_static_member = (var_offset, var_info)
                else
                    current_variable_offset = var_offset
                    type_refs[current_variable_offset] = var_info
                    offset_to_kind[current_variable_offset] = :variable

                    # Ensure we don't leak param context
                    current_param_offset = nothing
                    current_param_level = nothing
                end
            end
        end
        
        # NEW: Detect varargs (DW_TAG_unspecified_parameters)
        if contains(line, "DW_TAG_unspecified_parameters")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                # If we are inside a function context, mark it as varargs
                if !isnothing(current_function_offset) && !isnothing(current_level) &&
                   !isnothing(current_function_level) && current_level > current_function_level
                   
                   # Update type_refs
                   if !haskey(type_refs, current_function_offset)
                       type_refs[current_function_offset] = Dict{String,Any}()
                   end
                   if isa(type_refs[current_function_offset], Dict)
                       type_refs[current_function_offset]["is_vararg"] = true
                   end
                   
                   # Update return_types if function is already registered
                   function_key = open_function_key()
                   if !isnothing(function_key) && haskey(return_types, function_key)
                       return_types[function_key]["is_vararg"] = true
                   end
                end
            end
        end

        # Detect formal parameter. Only a subprogram's are read here; a
        # DW_TAG_subroutine_type's were collected in pass 1.
        # Example: <2><7a>: DW_TAG_formal_parameter
        if contains(line, "DW_TAG_formal_parameter")
            offset_match = match(r"<\d+><([^>]+)>", line)
            if !isnothing(offset_match)
                current_param_offset = "0x" * offset_match.captures[1]
                current_param_level = current_level

                # Witness the DIE-tree arity. Only direct children of the
                # subprogram DIE are its parameters — a DW_TAG_subroutine_type's
                # own parameters live outside the function subtree entirely.
                if !isnothing(current_function_level) && !isnothing(current_level) &&
                   current_level == current_function_level + 1
                    formal_params_in_die += 1
                end

                # RESET VARIABLE CONTEXT
                current_variable_offset = nothing

                type_refs[current_param_offset] = Dict{String,Any}(
                    "kind" => "parameter",
                    "name" => nothing,
                    "type" => nothing,
                    "position" => length(params_for_this_function),
                    # DW_AT_artificial marks a parameter the compiler synthesized
                    # rather than the programmer writing it — for a member function
                    # that is the implicit `this`. It is the only way to recognise a
                    # receiver on a DECLARATION DIE, where the parameter has a type
                    # but no name, so it decides the synthesized name below.
                    "artificial" => false
                )
                offset_to_kind[current_param_offset] = :parameter
            end
        end
        
        # Process Global Variable Attributes
        var_info = nothing
        if !isnothing(current_variable_offset) && haskey(type_refs, current_variable_offset) &&
           haskey(offset_to_kind, current_variable_offset) && offset_to_kind[current_variable_offset] == :variable
            var_info = type_refs[current_variable_offset]
        elseif current_static_member !== nothing
            var_info = current_static_member[2]
            contains(line, "DW_AT_external") &&
                (static_member_decls[current_static_member[1]] = var_info)
        end
        if var_info !== nothing
           # The symbol the loader binds (a namespace member's, a static data
           # member's, an ABI-tagged name's), the declaration a definition
           # completes, a member's access as written, and a value with no
           # storage (`constexpr`, an in-class initialised `static const`).
           if contains(line, "DW_AT_linkage_name")
               lm = match(r":\s*([^:\s]+)\s*$", line)
               lm === nothing || (var_info["linkage"] = String(lm.captures[1]))
           elseif contains(line, "DW_AT_specification")
               sm = match(r"<(0x[^>]+)>", line)
               sm === nothing || (var_info["specification"] = String(sm.captures[1]))
           elseif contains(line, "DW_AT_accessibility")
               am = match(r"DW_AT_accessibility\s*:\s*(\d+)", line)
               am === nothing || (var_info["accessibility"] =
                   get(("public", "protected", "private"), parse(Int, am.captures[1]), nothing))
           elseif contains(line, "DW_AT_const_value")
               var_info["const_value"] = true
           end

           if contains(line, "DW_AT_name")
               name_match = match(r":\s*([^:]+)\s*$", line)
               if !isnothing(name_match)
                   var_info["name"] = String(strip(name_match.captures[1]))
               end
           end
           
           if contains(line, "DW_AT_type")
               type_match = match(r"<(0x[^>]+)>", line)
               if !isnothing(type_match)
                   var_info["type"] = String(type_match.captures[1])
               end
           end
           
           if contains(line, "DW_AT_external")
               # Usually DW_AT_external : 1
               var_info["external"] = true
           end
           
           if contains(line, "DW_AT_declaration")
               var_info["declaration"] = true
           end
        end

        # Only process attributes at the function level (not in child tags like parameters)
        in_function_context = !isnothing(current_function_offset) &&
                             !isnothing(current_level) &&
                             !isnothing(current_function_level) &&
                             current_level == current_function_level

        # Extract function name (for C functions without mangling)
        # Example: <2f>   DW_AT_name        : (indexed string: 0xc): test_sin
        if contains(line, "DW_AT_name") && in_function_context && isnothing(current_function_name)
            name_match_quotes = match(r"DW_AT_name\s*\(\"([^\"]+)\"\)", line)
            if !isnothing(name_match_quotes)
                current_function_name = String(name_match_quotes.captures[1])
            else
                name_match = match(r"DW_AT_name\s*:\s*(?:\([^)]*\):\s*)?(.*)$", line)
                if !isnothing(name_match)
                    current_function_name = String(strip(name_match.captures[1]))
                end
            end
        end

        # Extract linkage name (mangled name for C++ functions)
        # Example: <5c>   DW_AT_linkage_name: (indexed string: 0x8): _ZN10Calculator5powerEdd
        # Definition vs declaration, for the object-pointer fact below.
        # `low_pc` / `ranges` / `high_pc` mean this DIE has a body. Clang puts
        # `DW_AT_object_pointer` on that body for an instance method and omits
        # it for a static member.
        if in_function_context && contains(line, "DW_AT_declaration")
            current_fn_is_declaration = true
        end
        # The subprogram's OWN attributes only: a formal parameter's lines sit a
        # level deeper, so `this`'s `DW_AT_artificial` is not the function's.
        if in_function_context && contains(line, "DW_AT_artificial")
            current_fn_is_artificial = true
        end
        if in_function_context && contains(line, "DW_AT_deleted")
            current_fn_is_deleted = true
        end
        if in_function_context && contains(line, "DW_AT_accessibility")
            # `DW_AT_accessibility: 1	(public)`: 1 public, 2 protected, 3 private.
            am = match(r"DW_AT_accessibility\s*:\s*(\d+)", line)
            if am !== nothing
                current_fn_accessibility = get(("public", "protected", "private"),
                                               parse(Int, am.captures[1]), nothing)
            end
        end
        if in_function_context && contains(line, "DW_AT_object_pointer")
            current_fn_saw_object_pointer = true
        end
        if in_function_context && (contains(line, "DW_AT_low_pc") ||
                                   contains(line, "DW_AT_high_pc") ||
                                   contains(line, "DW_AT_ranges"))
            current_fn_has_code = true
        end
        if in_function_context && contains(line, "DW_AT_inline")
            current_fn_is_inline = true
        end
        if in_function_context && contains(line, "DW_AT_abstract_origin")
            current_fn_is_concrete = true
        end

        if contains(line, "DW_AT_linkage_name") && in_function_context
            # Extract just the mangled name after the last colon
            linkage_match = match(r":\s*([^:\s]+)\s*$", line)
            if !isnothing(linkage_match)
                current_function_linkage = String(strip(linkage_match.captures[1]))  # Convert SubString to String
                current_function_own_linkage = current_function_linkage
                if !isnothing(current_function_offset)
                    linkage_by_offset[current_function_offset] = current_function_linkage
                end
                # A destructor declared in a record: `D4` is clang's unified
                # spelling, `D1`/`D2` a variant's. A constructor's marker may
                # carry ABI tags before its `E` (`_structor_marker`): every
                # constructor libc++ keeps out of its ABI does, and its
                # `std::string` from a pointer and a length was not seen.
                if current_function_parent !== nothing &&
                   current_function_parent[2] in ("DW_TAG_class_type", "DW_TAG_structure_type")
                    occursin(r"D[124]Ev$", current_function_linkage) &&
                        get!(destructor_of, current_function_parent[1], current_function_linkage)
                    _structor_marker(current_function_linkage, ("C1", "C2", "C4")) === nothing ||
                        push!(get!(() -> String[], constructors_of, current_function_parent[1]), current_function_linkage)
                    push!(get!(() -> String[], methods_of, current_function_parent[1]), current_function_linkage)
                end
            end
        end

        # Follow DW_AT_specification to the declaration that owns the mangled name.
        #
        # An out-of-line C++ method definition carries NEITHER DW_AT_linkage_name
        # NOR DW_AT_name — only a back-reference to its in-class declaration:
        #
        #   <2><b3> DW_TAG_subprogram        <- declaration: linkage_name; params UNNAMED
        #   <1><cc> DW_TAG_subprogram        <- definition: low_pc, object_pointer,
        #             DW_AT_specification: <0xb3>    params NAMED (incl. `this`)
        #
        # Without this link `function_key` is `nothing` for the definition DIE, so
        # finalize_current_function! discarded it whole and the only signature ever
        # recorded was the declaration's — whose parameters are all unnamed and are
        # therefore dropped by the name gate on the parameter push. That is the
        # single source of BOTH the "extracted 0, DIE tree has N" arity warnings and
        # the generic argN parameter names in generated wrappers, and it is why a
        # real method's `this` never survived extraction (found via Dear ImGui,
        # 2026-08-09).
        #
        # Adopting the declaration's key makes the definition merge onto it. The
        # non-empty-wins rule already in finalize_current_function! then prefers the
        # definition's real parameter list over the declaration's empty one,
        # regardless of which DIE closes first.
        if contains(line, "DW_AT_specification") && in_function_context
            spec_match = match(r"DW_AT_specification\s*:\s*<(0x[0-9a-fA-F]+)>", line)
            if !isnothing(spec_match)
                spec_target = String(spec_match.captures[1])
                if haskey(linkage_by_offset, spec_target)
                    current_function_linkage = linkage_by_offset[spec_target]
                end
            end
        end

        # (noexcept is NOT read from DWARF: there is no DW_AT_noexcept, and a
        # substring match on "noexcept" here flagged any function whose name
        # contained it. Unwinding is decided from the IR — `_nounwind_definitions`.)

        # Extract virtuality
        # Example: <60>   DW_AT_virtuality  : 1 (virtual)
        if contains(line, "DW_AT_virtuality") && in_function_context
            # Virtuality is usually 1 (virtual) or 2 (pure virtual)
            virt_match = match(r":\s*(\d+)", line)
            if !isnothing(virt_match)
                is_virtual = parse(Int, virt_match.captures[1]) > 0
                current_fn_is_virtual = is_virtual
                current_fn_is_pure = parse(Int, virt_match.captures[1]) == 2
                
                # Store this temporarily in type_refs for the current function offset
                if !isnothing(current_function_offset)
                    if !haskey(type_refs, current_function_offset)
                        type_refs[current_function_offset] = Dict{String,Any}()
                    end
                    if isa(type_refs[current_function_offset], Dict)
                        type_refs[current_function_offset]["is_virtual"] = is_virtual
                    end
                end
            end
        end

        # The member's slot in its class's vtable, an index from the address
        # point: `DW_AT_vtable_elem_location: 2 byte block: 10 2 (DW_OP_constu: 2)`
        # (clang and GCC write `DW_OP_constu`; a `DW_OP_lit<n>` says the same).
        if in_function_context && contains(line, "DW_AT_vtable_elem_location")
            slot_match = match(r"\(DW_OP_(?:constu: |lit)(\d+)\)\s*$", line)
            slot_match === nothing || (current_fn_vtable_slot = parse(Int, slot_match.captures[1]))
        end

        # Extract function return type reference
        # CRITICAL: Only match DW_AT_type at the function's own level, not from parameters!
        if contains(line, "DW_AT_type") && in_function_context && !function_processed
            type_match = match(r"<(0x[^>]+)>", line)
            if !isnothing(type_match)
                type_ref = String(type_match.captures[1])  # Convert SubString to String
                # Resolve the type reference (follows pointer/const/reference chains)
                c_type = resolve_type(type_ref, type_refs)
                # A qualified `void` return (`const nothing f()`, a typedef of
                # `const void`) is a `void` return: the qualifier is dropped,
                # and the entry is the one a function with no DW_AT_type gets.
                occursin(r"^(?:(?:const|volatile)\s+)+void$", c_type) && (c_type = "void")

                # Map to Julia type using comprehensive mapping
                # Check if it's a struct/class type first
                julia_type = if haskey(type_refs, type_ref) && isa(type_refs[type_ref], Dict) &&
                               get(type_refs[type_ref], "kind", nothing) in ["struct", "class"]
                    # It's a struct/class - use the struct name as the Julia type
                    c_type
                else
                    # Return position: `T&` must be a pointer, not a Ref — see
                    # as_return_julia_type.
                    as_return_julia_type(c_type, dwarf_type_to_julia(c_type))
                end
                type_size = get_type_size(c_type)

                # Use linkage name (C++) or fall back to function name (C)
                function_key = open_function_key()

                # Check for virtuality, varargs, and noexcept stored earlier
                is_virtual = false
                is_vararg = false
                is_noexcept = false
                if !isnothing(current_function_offset) && haskey(type_refs, current_function_offset) &&
                   isa(type_refs[current_function_offset], Dict)
                    is_virtual = get(type_refs[current_function_offset], "is_virtual", false)
                    is_vararg = get(type_refs[current_function_offset], "is_vararg", false)
                    is_noexcept = get(type_refs[current_function_offset], "is_noexcept", false)
                end

                # Store if we have a function identifier
                if !isnothing(function_key)
                    # This entry is rebuilt by every DIE of the key that has a
                    # return type, the in-class declaration of a LATER compile
                    # unit included. `has_object_pointer` is a definition's
                    # fact, recorded when that DIE closed; a declaration that
                    # follows must not erase it. It did: a static member with
                    # a non-void return, declared again by a unit after the
                    # one defining it, lost its `false` and was wrapped with a
                    # receiver it does not take. Which unit comes first
                    # follows the IR files' names, so it showed on some hosts
                    # only (CI's LLVM 22 cells, 2026-11-15).
                    kept_object_pointer = haskey(return_types, function_key) ?
                        get(return_types[function_key], "has_object_pointer", nothing) : nothing
                    # ...and so are a definition's parameters (`definition_params`).
                    kept_params = (haskey(return_types, function_key) && function_key in definition_params) ?
                        get(return_types[function_key], "parameters", nothing) : nothing
                    return_types[function_key] = Dict(
                        "c_type" => c_type,
                        "julia_type" => julia_type,
                        "size" => type_size,
                        "is_virtual" => is_virtual, # NEW: Store virtuality
                        "is_vararg" => is_vararg,   # NEW: Store varargs status
                        "is_noexcept" => is_noexcept, # NEW: Store noexcept status
                        "parameters" => params_for_this_function  # NEW: Use params_for_this_function
                    )
                    # A SIMD vector returned by value (`_vector_size`).
                    r_vec = _vector_size(type_ref, type_refs; base_sizes = base_byte_size)
                    r_vec === nothing || (return_types[function_key]["vector_size"] = r_vec)
                    kept_object_pointer isa Bool &&
                        (return_types[function_key]["has_object_pointer"] = kept_object_pointer)
                    kept_params === nothing || (return_types[function_key]["parameters"] = kept_params)
                end
                function_processed = true  # Mark as processed
            end
        end

        # Extract parameter attributes (name and type).
        #
        # A parameter belongs to the function only if its DIE is a DIRECT child
        # of the subprogram. The old `level > function_level` test admitted any
        # deeper DIE anywhere later in the CU, which is what let a
        # DW_TAG_subroutine_type's parameter — and through it a struct member —
        # be attributed to a function it has nothing to do with.
        param_is_direct_child = !isnothing(current_param_level) &&
                                !isnothing(current_function_level) &&
                                current_param_level == current_function_level + 1

        if !isnothing(current_param_offset) && haskey(type_refs, current_param_offset) &&
           haskey(offset_to_kind, current_param_offset) && offset_to_kind[current_param_offset] == :parameter &&
           param_is_direct_child

            param_info = type_refs[current_param_offset]

            # DW_AT_artificial seen BEFORE DW_AT_type — the push below reads it.
            if contains(line, "DW_AT_artificial")
                param_info["artificial"] = true
            end

            # Extract parameter name
            if contains(line, "DW_AT_name")
                name_match_quotes = match(r"DW_AT_name\s*\(\"([^\"]+)\"\)", line)
                if !isnothing(name_match_quotes)
                    param_info["name"] = String(name_match_quotes.captures[1])
                else
                    name_match = match(r"DW_AT_name\s*:\s*(?:\([^)]*\):\s*)?(.*)$", line)
                    if !isnothing(name_match)
                        param_info["name"] = String(strip(name_match.captures[1]))
                    end
                end
            end

            # Extract parameter type
            if contains(line, "DW_AT_type")
                type_match = match(r"<(0x[^>]+)>", line)
                if !isnothing(type_match)
                    param_info["type"] = String(type_match.captures[1])

                    # A parameter's ABI identity is its TYPE and POSITION; the name
                    # is documentation. Requiring a name here dropped every
                    # parameter of every declaration-only DIE — which is where the
                    # implicit `this` lives, and which is the whole of a function
                    # whose definition is in another TU. That produced signatures
                    # short by one or more arguments (the "extracted 0, DIE tree
                    # has N" warnings) and, for a method, a receiver the generators
                    # then had to guess at. Keep it and synthesize a name.
                    #
                    # DW_AT_artificial distinguishes a compiler-synthesized
                    # parameter from a programmer-written one — on a member
                    # function that is exactly the implicit `this`. Naming it
                    # "this" is load-bearing: both generators skip receiver
                    # synthesis when `params[1]["name"] == "this"`, so calling it
                    # `arg0` would let them inject a SECOND receiver.
                    type_ref = param_info["type"]
                    c_type = resolve_type(type_ref, type_refs)
                    julia_type = cpp_to_julia_type(c_type, struct_names, enum_names)

                    pos = get(param_info, "position", length(params_for_this_function))
                    resolved_name = if !isnothing(param_info["name"])
                        param_info["name"]
                    elseif get(param_info, "artificial", false) && pos == 0
                        "this"
                    else
                        "arg$(pos)"
                    end

                    param_dict = Dict(
                        "name" => resolved_name,
                        "c_type" => c_type,
                        "julia_type" => julia_type,
                        "position" => param_info["position"]
                    )
                    # A SIMD vector by value (`_vector_size`): its `c_type` is
                    # the array of its lanes.
                    p_vec = _vector_size(type_ref, type_refs; base_sizes = base_byte_size)
                    p_vec === nothing || (param_dict["vector_size"] = p_vec)

                    # If this is a function pointer, preserve the full signature
                    if startswith(c_type, "function_ptr(")
                        param_dict["function_pointer_signature"] = c_type
                        # …and the typedef it is declared with.
                        fp_td = _function_pointer_typedef(type_ref, type_refs)
                        fp_td === nothing || (param_dict["function_pointer_typedef"] = fp_td)
                    end

                    push!(params_for_this_function, param_dict)
                    pending_param_dict = param_dict  # for a trailing DW_AT_artificial

                    # Reset param offset to avoid re-processing
                    current_param_offset = nothing
                    current_param_level = nothing
                end
            end
        end
    end

    # Close the last function — a dump that ends without a terminator at the
    # subprogram's depth leaves it open, and every function around it.
    finalize_current_function!()
    while !isempty(enclosing_functions)
        resume_enclosing_function!()
        finalize_current_function!()
    end

    if isempty(return_types)
        @warn "No DWARF return type info found (compile with -g flag)"
    end

    # A constructor's or destructor's variants share one declaration and so
    # one key, and every definition's parameters were merged into it: the last
    # variant read decided what all of them took. A base-object variant of a
    # class with a virtual base takes the VTT after `this`, so by the order
    # clang emitted them in, a complete-object destructor that takes one
    # argument was `(this, vtt)`, or a base-object constructor that takes two
    # was `(this)`. Such a variant is the definition with exactly one
    # parameter more than its declaration. It gets an entry under its own
    # symbol, the declaration's facts with its own list and the VTT marked
    # `artificial`, and the unified key keeps (or gets back) the declared
    # list. After the walk, because a declaration may follow its definitions.
    for own in sort!(collect(keys(variant_definitions)))
        v = variant_definitions[own]
        declared = get(declared_param_counts, v.key, nothing)
        unified = get(return_types, v.key, nothing)
        (declared === nothing || unified === nothing || haskey(return_types, own)) && continue
        (v.count == declared + 1 && length(v.params) == v.count && v.count >= 2 &&
         get(v.params[1], "name", "") == "this") || continue
        vtt = copy(v.params[2])
        vtt["artificial"] = true
        entry = copy(unified)
        entry["parameters"] = Any[v.params[1], vtt, v.params[3:end]...]
        return_types[own] = entry
        die_param_counts[own] = v.count
        if length(get(unified, "parameters", [])) == v.count
            unified["parameters"] = Any[(q = copy(p); q["position"] = i - 1; q) for (i, p) in
                                        enumerate(p for (j, p) in enumerate(v.params) if j != 2)]
        end
        die_param_counts[v.key] = declared
    end

    # Every extracted signature must match the DIE tree it came from.
    check_param_arity!(return_types, die_param_counts)

    # Children indexed by parent offset, built ONCE. The inheritance and
    # template-param lookups below are per-struct questions ("which DIEs name me
    # as parent?") that were each answered by rescanning all of `type_refs` —
    # `aggregates × DIEs × 2`, quadratic in the binary. Measured on Hub curl:
    # 196841 DIEs, 6594 aggregates, 415s to parse, of which nearly all was two
    # scans that found NOTHING — curl is C, so it has zero DW_TAG_inheritance and
    # zero template params. Every C library paid the full bill to build two empty
    # arrays. 415s → 3.5s with this index, byte-identical output.
    #
    # Built in dump order (pass 2 added parameter and variable DIEs, so the
    # order is taken again), which puts each parent's children in declaration
    # order: template parameters keep the order they are written in.
    die_order = _die_order(type_refs)
    children_by_parent = Dict{Any,Vector{Any}}()
    for off in die_order
        die = type_refs[off]
        isa(die, Dict) || continue
        parent = get(die, "parent", nothing)
        parent === nothing && continue
        push!(get!(() -> Any[], children_by_parent, parent), die)
    end

    # A type the provenance gate drops: declared in a toolchain header, or an
    # anonymous type named after a parent the gate drops. The second is how a
    # lambda's closure type arrives. It is declared at the lambda, in the
    # project's source, but it is reached only through the libc++ record that
    # stores it (`__func<(lambda at <path>:<line>:<col>), …>`), and its name,
    # taken from that record, carries the lambda's path and line. Emitted, it
    # was a dead type that changed name whenever the checkout moved or the
    # source above the lambda gained a line. Measured on llama.cpp: 53 of
    # them, and no function, global or other struct reached one.
    drops_type(ti) = _dropped_by_provenance(ti, type_refs)

    # Extract struct definitions with member information.
    #
    # Keys are the bare DWARF name, as everything downstream keys them
    # (`resolve_type`, member and signature `c_type`s, a method's innermost
    # class scope), so one name can have several definitions: the same type in
    # many compile units, spelled differently by C and C++ (`_Bool`/`bool`, an
    # anonymous member `_anon1` against a named `data`), with or without a
    # vtable home's `__clang_vtable`; or distinct types that share a name (a
    # pimpl `impl` per class). Every definition is collected and one is kept by
    # content (`_canonical_definition`). The last one written used to win, in
    # `type_refs`' hash order, so the choice changed with the Julia release.
    struct_defs = Dict{String,Dict{String,Any}}()
    struct_candidates = Dict{String,Vector{Dict{String,Any}}}()
    toolchain_candidates = Dict{String,Vector{Dict{String,Any}}}()   # dropped by provenance
    decl_files_of = Dict{String,Vector{String}}()                    # headers, per bare name
    member_files_of = Dict{String,Vector{String}}()                  # where its members are defined
    record_facts = Dict{String,Dict{String,Any}}()   # → record_abi, see below
    empty_unions = Set{String}()                     # the unions with no member among them
    destructor_by_name = Dict{String,String}()       # → record_abi's string_layout
    constructors_by_name = Dict{String,Vector{String}}()
    methods_by_name = Dict{String,Vector{String}}()
    record_kind_by_name = Dict{String,String}()      # "class" or "struct": a member's default accessibility
    # Enums some unit DEFINES: a member of one of these keeps its enum
    # (`_declared_enum_member!`).
    defined_enum_names = Set{String}(String(get(ti, "name", "")) for ti in values(type_refs)
                                     if ti isa Dict && get(ti, "kind", nothing) == "enum" &&
                                        get(ti, "declaration", false) != true)
    for offset in die_order
        type_info = type_refs[offset]
        if isa(type_info, Dict) && get(type_info, "kind", nothing) in ["struct", "class", "union"]
            struct_name = get(type_info, "name", "unknown")
            if struct_name != "unknown" && struct_name != "unknown_struct" && struct_name != "unknown_class" && struct_name != "unknown_union"
                let dk = get(destructor_of, offset, nothing)
                    dk === nothing || get!(destructor_by_name, String(struct_name), dk)
                end
                let ck = get(constructors_of, offset, nothing)
                    if ck !== nothing
                        append!(get!(() -> String[], constructors_by_name, String(struct_name)), ck)
                        get!(record_kind_by_name, String(struct_name), String(type_info["kind"]))
                    end
                end
                let mk = get(methods_of, offset, nothing)
                    if mk !== nothing
                        append!(get!(() -> String[], methods_by_name, String(struct_name)), mk)
                        get!(record_kind_by_name, String(struct_name), String(type_info["kind"]))
                    end
                end
                let mf = get(member_def_files_of_record, offset, nothing)
                    mf === nothing || append!(get!(() -> String[], member_files_of, String(struct_name)), mf)
                end
                # Every named DEFINITION (a declaration has no byte_size), before
                # any provenance or member filter: calling a function that takes
                # `std::string_view` by value needs the ABI facts of a type the
                # API tables below deliberately leave out.
                if haskey(type_info, "byte_size")
                    has_base = any(d -> isa(d, Dict) && get(d, "kind", nothing) == "inheritance",
                                   get(children_by_parent, offset, ()))
                    facts_entry = Dict{String,Any}(
                        "byte_size" => type_info["byte_size"],
                        "pass" => _record_pass_convention(get(type_info, "calling_convention", nothing)),
                        # No data member and no base: the record has no bytes a
                        # callee reads. A union with no member is one too (the
                        # end of `std::variant`'s chain of unions), and a class
                        # with virtuals has its `_vptr` member.
                        "empty" => isempty(get(type_info, "members", [])) && !has_base)
                    # Where the record is declared (`std`, `std::__cxx11`, ""
                    # at global scope), when the tree settled it: what lets the
                    # ownership unit write the type's own name
                    # (`OwnershipUnit.plan`).
                    let sc = _stated_scope(type_info, type_refs)
                        sc === nothing || (facts_entry["scope"] = sc)
                    end
                    _merge_record_facts!(record_facts, String(struct_name), facts_entry)
                    facts_entry["empty"] && type_info["kind"] == "union" && push!(empty_unions, String(struct_name))
                end

                # Resolve member types to Julia types
                resolved_members = []
                for member in get(type_info, "members", [])
                    member_type_ref = get(member, "type", nothing)
                    if !isnothing(member_type_ref)
                        c_type = resolve_type(member_type_ref, type_refs)
                        # An enum only declared here is the integer it is
                        # (`_declared_enum_member!`).
                        declared_enum = Dict{String,Any}("c_type" => c_type)
                        _declared_enum_member!(declared_enum, member_type_ref, type_refs, defined_enum_names, resolve_type)
                        c_type = declared_enum["c_type"]
                        julia_type = cpp_to_julia_type(c_type, struct_names, enum_names)
                        # `get_type_size` only knows primitives; any other
                        # member's size comes from its type's DIE chain
                        # (`_die_byte_size`): an embedded record, an enum, a
                        # typedef of either, an array of anything (`float v[3]`
                        # carries no byte_size of its own). A size of 0 stops the
                        # emitters' running offset, and GeneratorCpp's layout
                        # proof then emits the whole record as a byte blob.
                        m_size = get_type_size(c_type)
                        m_size == 0 &&
                            (m_size = _die_byte_size(member_type_ref, type_refs; base_sizes = base_byte_size))
                        if m_size == 0
                            am = match(r"^(.+?)((?:\[\d+\])+)$", c_type)
                            if am !== nothing
                                es = get_type_size(strip(String(am.captures[1])))
                                dims = [parse(Int, d.captures[1]) for d in eachmatch(r"\[(\d+)\]", String(am.captures[2]))]
                                if es > 0 && !isempty(dims)
                                    m_size = es * prod(dims)
                                end
                            end
                        end
                        member_resolved = Dict(
                            "name" => get(member, "name", "unknown"),
                            "c_type" => c_type,
                            "julia_type" => julia_type,
                            "size" => m_size,
                            "offset" => let v = get(member, "offset", nothing); isnothing(v) ? nothing : v end
                        )
                        haskey(declared_enum, "declared_enum") &&
                            (member_resolved["declared_enum"] = declared_enum["declared_enum"])
                        # Propagate bitfield attributes if present
                        for bf_key in ["bit_size", "data_bit_offset", "bit_offset_legacy"]
                            if haskey(member, bf_key)
                                member_resolved[bf_key] = member[bf_key]
                            end
                        end
                        # C11 anonymous member: C injects its members into the
                        # enclosing scope, so the generator forwards them.
                        if get(member, "anonymous_member", false) == true
                            member_resolved["anonymous_member"] = true
                        end
                        # The alignment the member asked for (DW_AT_alignment),
                        # or a vector's, which is its size and carries no
                        # attribute (an array of vectors too). Natural
                        # alignment is left to the reader.
                        m_align = get(member, "alignment", nothing)
                        m_vec = _vector_size(member_type_ref, type_refs; base_sizes = base_byte_size, arrays = true)
                        if m_vec !== nothing
                            member_resolved["vector_size"] = m_vec
                            ispow2(m_vec) && (m_align = max(something(m_align, 1), m_vec))
                        elseif m_align !== nothing && m_align == m_size && ispow2(m_size) && endswith(c_type, "]")
                            # An array aligned to its own size (cglm's `vec4`,
                            # `float[4]` aligned 16) is what a vector looked like
                            # in metadata from before `vector_size`. `null` says
                            # this one was looked at and is not a vector.
                            member_resolved["vector_size"] = nothing
                        end
                        m_align === nothing || (member_resolved["alignment"] = m_align)
                        # Whether a wrapper may write it, and as what
                        # (`_member_type_facts`).
                        merge!(member_resolved, _member_type_facts(member_type_ref, type_refs))
                        push!(resolved_members, member_resolved)
                    end
                end

                # A toolchain record with no member of its own has an entry only
                # when its bytes come from its non-virtual bases (libstdc++'s
                # `std::tuple` and `_Tuple_impl`, `std::optional` and
                # `_Optional_payload`, libc++'s `__tuple_impl`):
                # `_promote_toolchain_records!` lays it out from them.
                from_bases = isempty(resolved_members) && drops_type(type_info) &&
                    any(d -> isa(d, Dict) && get(d, "kind", nothing) == "inheritance" &&
                             get(d, "virtual", false) != true,
                        get(children_by_parent, offset, ()))
                # Every DEFINED library record has an entry, members or not
                # (2026-11-14): a derived class that adds methods and no field
                # (Bullet's `btBoxShape`, `btQuaternion`; 39 of its 603 records),
                # a stateless functor, an interface. Without one the wrapper had
                # no `STRUCT_SIZES` entry to size the class's constructor
                # storage by, every class deriving from it lost the bases above
                # it (`btConvexInternalShape` carried a 32-byte pad where
                # `btCollisionShape`'s fields belong), and graph mode could not
                # see what it derives from. The entry carries `members = []` and
                # `base_classes`; GeneratorCpp flattens the bases into fields,
                # and the thunk side reads a record's class from its bases'
                # leaves. A declaration has no `byte_size`; a size-0 record is
                # GNU C's empty struct, which has nothing to size; an anonymous
                # record exists to be embedded; a lambda's closure type cannot be
                # named. A virtual base is flattened by nobody, so such a record
                # gets its entry and keeps every refusal it had.
                library_defined = isempty(resolved_members) && !drops_type(type_info) &&
                    _memberless_record_entry(String(struct_name), type_info)
                if !isempty(resolved_members) || from_bases || library_defined
                    struct_def = Dict{String,Any}(
                        "kind" => get(type_info, "kind", "struct"),
                        "byte_size" => get(type_info, "byte_size", "0x0"),
                        "members" => resolved_members
                    )
                    # Synthesized name (see the anonymous-aggregate pass) — the
                    # generator emits these as ABI-exact embeddable types rather
                    # than as user-facing API surface.
                    if get(type_info, "anonymous", false) == true
                        struct_def["anonymous"] = true
                    end
                    # `aligned(N)` on the record (DW_AT_alignment); see above.
                    haskey(type_info, "alignment") && (struct_def["alignment"] = type_info["alignment"])

                    # Add inheritance information if available
                    base_classes = []
                    for inh_info in get(children_by_parent, offset, ())
                        if isa(inh_info, Dict) && get(inh_info, "kind", nothing) == "inheritance"
                            base_type_ref = get(inh_info, "base_type", nothing)
                            if !isnothing(base_type_ref)
                                base_type = resolve_type(base_type_ref, type_refs)
                                base_entry = Dict{String,Any}(
                                    "type" => base_type,
                                    "accessibility" => get(inh_info, "accessibility", "public"),
                                    # Byte offset of this base's subobject in the
                                    # derived object (0 for the primary base)
                                    "offset" => get(inh_info, "offset", 0),
                                    "virtual" => get(inh_info, "virtual", false)
                                )
                                # Virtual base: static offset is meaningless; the
                                # object's vtable holds the real offset at this
                                # (negative) byte position from the address point.
                                if haskey(inh_info, "vbase_vtable_offset")
                                    base_entry["vbase_vtable_offset"] = inh_info["vbase_vtable_offset"]
                                end
                                # Where the base is declared, as its own entry
                                # would state it (`_stated_scope`): `type` is the
                                # bare name, which a type of this library can
                                # share (`mini::exception : std::exception`, a
                                # toolchain base no split renames), and the
                                # generator then tells the two apart by scope.
                                let bti = get(type_refs, base_type_ref, nothing)
                                    sc = bti isa AbstractDict ? _stated_scope(bti, type_refs) : nothing
                                    sc === nothing || (base_entry["scope"] = sc)
                                end
                                push!(base_classes, base_entry)
                            end
                        end
                    end
                    if !isempty(base_classes)
                        # type_refs is a Dict — iteration order is arbitrary.
                        # Sort by subobject offset (primary base first) so
                        # consumers see a deterministic, layout-ordered list.
                        sort!(base_classes, by = b -> (get(b, "offset", 0), get(b, "type", "")))
                        struct_def["base_classes"] = base_classes
                    end

                    # The namespaces and records this one is declared in
                    # (`boost::core`, `std::__1`, "" at global scope), when the
                    # tree settled it. The C++ generator's STL screen matches
                    # bare names, which is all DWARF keys records by; this is
                    # what tells `boost::core::basic_string_view<char>` from
                    # `std::string_view`.
                    let sc = _stated_scope(type_info, type_refs)
                        sc === nothing || (struct_def["scope"] = sc)
                    end

                    # Add template parameters if available
                    template_params = []
                    for tmpl_info in get(children_by_parent, offset, ())
                        if isa(tmpl_info, Dict)
                            if get(tmpl_info, "kind", nothing) == "template_type"
                                type_ref = get(tmpl_info, "type", nothing)
                                param_type = !isnothing(type_ref) ? resolve_type(type_ref, type_refs) : "Any"
                                push!(template_params, Dict(
                                    "kind" => "type",
                                    "name" => get(tmpl_info, "name", "T"),
                                    "type" => param_type
                                ))
                            elseif get(tmpl_info, "kind", nothing) == "template_value"
                                type_ref = get(tmpl_info, "type", nothing)
                                param_type = !isnothing(type_ref) ? resolve_type(type_ref, type_refs) : "Int"
                                push!(template_params, Dict(
                                    "kind" => "value",
                                    "name" => get(tmpl_info, "name", "N"),
                                    "type" => param_type,
                                    "value" => get(tmpl_info, "value", nothing)
                                ))
                            end
                        end
                    end
                    if !isempty(template_params)
                        struct_def["template_params"] = template_params
                    end

                    # Provenance gate: a type declared in a toolchain header is
                    # not part of this library's API. Skipping it here — at the
                    # emission point, on the ACTUAL record being written — rather
                    # than post-filtering keeps the intent/output split that has
                    # bitten the generators repeatedly. Its layout is kept aside:
                    # the library may hold or pass it by value (`std::pair`), and
                    # `_promote_toolchain_records!` brings back exactly those.
                    # Where this definition was declared, beside the definition and
                    # not in it: `_canonical_definition` orders definitions by their
                    # text, and a header path must not decide which one is kept.
                    let p = String(get(type_info, "decl_file_path", ""))
                        isempty(p) || push!(get!(() -> String[], decl_files_of, struct_name), replace(p, '\\' => '/'))
                    end
                    if drops_type(type_info)
                        # A record the compiler made for itself (a coroutine's
                        # frame, and what is declared inside it) is not the
                        # toolchain's either: nothing names it, so nothing puts
                        # it back (`_promote_toolchain_records!`), and a
                        # function crossing one by value keeps its refusal.
                        _inside_compiler_made_record(type_info, type_refs) ||
                            push!(get!(() -> Dict{String,Any}[], toolchain_candidates, struct_name), struct_def)
                        continue
                    end

                    push!(get!(() -> Dict{String,Any}[], struct_candidates, struct_name), struct_def)
                end
            end
        end
    end
    # Which entry the bare-name rule kept, asked before the choices below mark
    # their winners (`_legacy_picks`).
    legacy_records = _legacy_picks(struct_candidates, shared_names, "record")
    for (struct_name, defs) in struct_candidates
        struct_defs[struct_name] = _canonical_definition(defs)
        _record_provenance!(struct_defs[struct_name], defs, get(decl_files_of, struct_name, String[]);
                            member_definition_files = get(member_files_of, struct_name, String[]))
    end
    _mark_shared_names!(struct_defs, legacy_records, shared_names, "record")
    toolchain_defs = Dict{String,Dict{String,Any}}(name => _canonical_definition(defs)
                                                   for (name, defs) in toolchain_candidates)
    for (name, defs) in toolchain_candidates
        _record_provenance!(toolchain_defs[name], defs, get(decl_files_of, name, String[]))
    end
    # An empty base holds no bytes, and a record with no members has no entry of
    # its own (`Tag` in `struct P : Tag { double a, b; }`, libstdc++'s
    # `__pair_base` under every `std::pair`). Say so on the base entry, or the
    # SysV classifier meets a name it cannot read and traps every by-value
    # crossing of the derived record. Only a 1-byte one: an `alignas` empty
    # base raises the derived record's alignment, which DWARF does not repeat.
    for defs in (struct_defs, toolchain_defs), (_, def) in defs
        for b in get(def, "base_classes", ())
            fk = _key_in(String(get(b, "type", "")), record_facts)
            fk === nothing && continue
            facts = record_facts[fk]
            get(facts, "empty", false) == true && _definition_byte_size(facts) == 1 &&
                (b["empty"] = true)
        end
    end
    # A member of a library record that is a toolchain's empty record
    # (`std::monostate`) has no entry either, and gets the same mark.
    for (_, def) in struct_defs, m in get(def, "members", ())
        t = _by_value_record_name(String(get(m, "c_type", "")))
        (t === nothing || _key_in(t, struct_defs) !== nothing) && continue
        fk = _key_in(t, record_facts)
        fk === nothing && continue
        facts = record_facts[fk]
        get(facts, "empty", false) == true && _definition_byte_size(facts) == 1 && (m["empty"] = true)
    end


    # Extract enum definitions with enumerator information. Keyed and chosen
    # like the records above: a nested enum's bare name (`Type`, `State`) can
    # name several enums.
    enum_defs = Dict{String,Dict{String,Any}}()
    enum_candidates = Dict{String,Vector{Dict{String,Any}}}()
    toolchain_enum_candidates = Dict{String,Vector{Dict{String,Any}}}()   # by `__enum__<name>`
    enum_scopes_of = Dict{String,Vector{String}}()
    enum_decl_files_of = Dict{String,Vector{String}}()
    # The constants of unnamed enums declared inside a record (`TObject`'s
    # `enum { kIsOnHeap = 0x01000000, … }`), by the record's key, in dump order
    # (`_class_anon_enum_constants!`).
    class_anon = Dict{String,Vector{Any}}()
    for offset in die_order
        type_info = type_refs[offset]
        if isa(type_info, Dict) && get(type_info, "kind", nothing) == "enum"
            enum_name = get(type_info, "name", "unknown")
            if enum_name in ("unknown", "unknown_enum")
                _collect_class_anon_enum!(class_anon, type_info, type_refs, resolve_type, drops_type)
            else
                # Get underlying type
                underlying_type_ref = get(type_info, "underlying_type", nothing)
                underlying_c_type = "int"  # Default
                if !isnothing(underlying_type_ref)
                    underlying_c_type = resolve_type(underlying_type_ref, type_refs)
                end
                underlying_julia_type = cpp_to_julia_type(underlying_c_type, struct_names, enum_names)

                # Get enumerators
                enumerators = get(type_info, "enumerators", [])

                # An enum DEFINED with no enumerators is a type too: C++'s
                # `enum class byte : unsigned char {};` (`std::byte`), a
                # library's `enum class Handle : uint32_t {};`. It crosses a
                # call as its underlying integer like any enum, and without an
                # entry it was a record with no layout: `struct byte end` and
                # an ABI trap. An opaque declaration (`enum class E : int;`)
                # says neither what it is an integer of nor what it holds, and
                # gets none. One a toolchain header declares is set aside like
                # a toolchain record, and comes back only where the library
                # names it (`_promote_toolchain_records!`).
                empty_definition = isempty(enumerators) && !isnothing(underlying_type_ref) &&
                                   get(type_info, "declaration", false) != true &&
                                   !isnothing(get(type_info, "byte_size", nothing))
                set_aside = empty_definition && drops_type(type_info)
                if !isempty(enumerators) || empty_definition
                    enum_key = set_aside ? "__enum__" * enum_name : enum_name
                    push!(get!(() -> Dict{String,Any}[], set_aside ? toolchain_enum_candidates : enum_candidates,
                               enum_key), Dict{String,Any}(
                        "kind" => "enum",
                        "underlying_type" => underlying_c_type,
                        "julia_type" => underlying_julia_type,
                        "byte_size" => get(type_info, "byte_size", "0x04"),
                        "enumerators" => enumerators
                    ))
                    # Scope and header beside the definition (see the records above).
                    let sc = _stated_scope(type_info, type_refs)
                        sc === nothing || push!(get!(() -> String[], enum_scopes_of, enum_key), sc)
                    end
                    let p = String(get(type_info, "decl_file_path", ""))
                        isempty(p) || push!(get!(() -> String[], enum_decl_files_of, enum_key), replace(p, '\\' => '/'))
                    end
                end
            end
        end
    end
    legacy_enums = _legacy_picks(enum_candidates, shared_names, "enum")
    for (enum_name, defs) in enum_candidates
        enum_defs[enum_name] = _canonical_definition(defs)
        _record_provenance!(enum_defs[enum_name], get(enum_scopes_of, enum_name, String[]),
                            get(enum_decl_files_of, enum_name, String[]))
    end
    _mark_shared_names!(enum_defs, legacy_enums, shared_names, "enum")
    _class_anon_enum_constants!(struct_defs, class_anon)
    # The toolchain's enumerator-less enums wait beside its records, under the
    # key they will have in `struct_defs`.
    for (enum_key, defs) in toolchain_enum_candidates
        toolchain_defs[enum_key] = _canonical_definition(defs)
        _record_provenance!(toolchain_defs[enum_key], get(enum_scopes_of, enum_key, String[]),
                            get(enum_decl_files_of, enum_key, String[]))
    end


    # Store enum_defs in struct_defs with special marker (for now, to maintain API compatibility)
    # Later we can extend the return type
    for (enum_name, enum_info) in enum_defs
        struct_defs["__enum__" * enum_name] = enum_info
    end

    # Toolchain records the library holds or passes BY VALUE get their layout
    # back (`_promote_toolchain_records!`). Here, not in a later pass: the
    # return repair below sizes a by-value return from `struct_defs`, and a
    # `std::pair` return left at size 0 is as unclassifiable as one typed `Any`.
    # Seeds are what the wrapper can reach, the dynamic-symbol gate every other
    # wrapped thing passes: an exported function (a constructor or destructor
    # through its unified C4/D4 DWARF key, `_structor_dwarf_key`) and an exported
    # global, less the standard library's own (`_is_stdlib_internal`, which
    # the function list screens with too). A library record seeds nothing by
    # itself; one reached by value is walked (`_promote_toolchain_records!`).
    # Without the gate, ggml-vulkan's hidden C++ promoted 123 Vulkan-Hpp records
    # (vk::Event, vk::Semaphore, …) that no exported function names (2026-11-08).
    # `exported === nothing` (no binary to ask, as in a parser test) falls back
    # to every function that is not the standard library's own.
    # A function `[types] instantiate` names (`api`) is the library's own
    # wherever it is declared, so it seeds like one (`std::make_shared<T>`).
    seed_fn = if exported === nothing
        Set(String(k) for k in keys(return_types) if !_stdlib_screened(String(k), "", api))
    else
        # Exported AND not the standard library's own, the two screens the
        # function list passes: libstdc++ gives `namespace std` default
        # visibility, so `std::map<…>::find` is in the dynamic table of a
        # -fvisibility=hidden build and seeded 55 `_Rb_tree_iterator`s and
        # friends for a llama.cpp no wrapper function returns one from.
        Set{String}(something(haskey(return_types, e) ? e : nothing, _structor_dwarf_key(e, return_types), "")
                    for e in exported if !_stdlib_screened(e, "", api))
    end
    toolchain_seeds = String[]
    taken = String[]                   # the parameters alone, for `_pointee_records`
    for (fkey, info) in return_types
        (isa(info, Dict) && String(fkey) in seed_fn) || continue
        push!(toolchain_seeds, String(get(info, "c_type", "")))
        for p in get(info, "parameters", [])
            push!(toolchain_seeds, String(get(p, "c_type", "")))
            push!(taken, String(get(p, "c_type", "")))
        end
    end
    # Every exported variable the library defines, under the symbol the loader
    # binds (`_library_variables`), which is what `exported` lists.
    library_variables = _library_variables(die_order, type_refs, static_member_decls)
    for v in library_variables
        get(v, "constant", false) && continue
        if !_is_system_decl_file(v["decl_file_path"]) &&
           (exported === nothing || v["symbol"] in exported)
            push!(toolchain_seeds, resolve_type(v["type"], type_refs))
        end
    end
    # ...and what the recipe names itself. A record of the library's own is here
    # already and seeds nothing, so what it holds stays as it was.
    isempty(named) || for t in _named_type_targets(named, die_order, type_refs)
        haskey(struct_defs, t) || push!(toolchain_seeds, t)
    end
    # The 1-byte empty records, the rule the empty-base marking above uses: a
    # record may hold one beside its real members (libstdc++'s `_Storage` holds
    # `_Empty_byte` beside the value of a `std::optional`, a fixed-extent
    # `std::span` its extent beside its pointer).
    empty_records = Set{String}(k for (k, f) in record_facts
                                if get(f, "empty", false) == true && _definition_byte_size(f) == 1)
    unlaid = Dict{String,String}()     # toolchain record → what stopped its layout
    by_reference = Set{String}(k for (k, f) in record_facts if get(f, "pass", nothing) == "reference")
    _promote_toolchain_records!(struct_defs, toolchain_defs, toolchain_seeds; empty_records, empty_unions, stopped = unlaid,
                               by_reference)
    # The system records the wrapper only names (`struct sockaddr_in *out`): their
    # sizes, and the layout of those a caller has to allocate.
    pointee_records = _pointee_records(struct_defs, toolchain_defs, record_facts, taken,
        Iterators.flatten((toolchain_seeds,
                           (String(get(m, "c_type", "")) for d in values(struct_defs) for m in get(d, "members", ()))));
        empty_records, empty_unions, by_reference)

    # ---- Repair by-value AGGREGATE return types that resolved to `Any` ----
    #
    # The in-loop return mapping ("Extract function return type reference",
    # above) decides "is this an aggregate?" from the DIE kind of the type the
    # subprogram POINTS AT — `kind in ["struct", "class"]` — not from the
    # RESOLVED type. `typedef struct mpack_tag_t mpack_tag_t;`, the ordinary C
    # spelling, makes that DIE a **typedef**, so the aggregate branch missed and
    # the name-only fallback mapper returned "Any" with size 0. That test also
    # never had a "union" branch — the same omission fixed in `resolve_type` on
    # 2026-08-01 for member resolution.
    #
    # The asymmetry is the tell: the PARAMETER path (~line 4229) resolves the
    # type and then maps it with the struct/enum-aware `cpp_to_julia_type`, so
    # the very same type is typed correctly as an argument and `Any` as a
    # return. `mpack_tag_cmp(mpack_tag_t, mpack_tag_t) -> int` extracted
    # perfectly while `mpack_tag_make_nil() -> mpack_tag_t` did not.
    #
    # Downstream an `Any` return is not a cosmetic defect: the function is
    # dropped rather than wrapped (an emitted one would trip
    # `_assert_no_any_ccall_return` and refuse the WHOLE wrapper), so the symbol
    # silently has no binding at all. Measured over the Hub before this fix:
    # 27 unreachable exports in mpack, every `mpack_tag_*` returning
    # `mpack_tag_t` by value.
    #
    # Deliberately a POST-PASS, not an inline fix. `struct_defs` is only
    # complete after the parse loop, and a subprogram DIE can precede the DIE of
    # the aggregate it returns, so an in-loop name test would be
    # order-dependent. And it only ever rewrites "Any": it cannot change a
    # return type that already mapped, so the blast radius is exactly the set of
    # functions that previously had no wrapper. In particular the `char*` →
    # `Cstring` mapping (and the whole Cstring return policy built on it) is
    # untouched, which a wholesale swap to `cpp_to_julia_type` would have broken.
    # TWO defects, not one — the size half also bites the DIRECT spelling.
    # When the DW_AT_type does point straight at the structure the kind test
    # matches and `julia_type` comes out right, but the size beside it is
    # `get_type_size(c_type)`, which only knows primitives and answers 0 for
    # every aggregate. A by-value struct return whose size is 0 is just as
    # unclassifiable downstream as one typed `Any`, so both fields are repaired
    # and they are repaired independently.
    for (_fname, _info) in return_types
        isa(_info, Dict) || continue
        _jt = get(_info, "julia_type", "")
        _sz = get(_info, "size", 0)
        # Nothing to do unless the type is unresolved or the size unmeasured.
        (_jt == "Any" || _sz == 0) || continue
        _ct = String(get(_info, "c_type", ""))
        # Pointers and arrays already map through the normal path; only a
        # by-value aggregate or enum can land here. `void` has size 0 too, and
        # falls out below because it is not a key in struct_defs.
        (isempty(_ct) || occursin("*", _ct) || occursin("[", _ct)) && continue
        _key = haskey(struct_defs, _ct) ? _ct :
               (haskey(struct_defs, "__enum__" * _ct) ? "__enum__" * _ct : nothing)
        _key === nothing && continue
        _jt == "Any" && (_info["julia_type"] = _ct)
        if _sz == 0
            _bs = get(struct_defs[_key], "byte_size", nothing)
            if !isnothing(_bs)
                _info["size"] = _metadata_int(_bs, 0)
            end
        end
    end
    
    # Process extracted variables into a clean dictionary, keyed by the symbol
    # the loader binds: `cfg::depth` is `_ZN3cfg5depthE`, and two `x`s in two
    # namespaces are two globals. A C++17 inline variable is defined in every
    # compile unit that uses it, and C and C++ spell a type differently, so the
    # entry is chosen like a record's. A static member with a value and no
    # storage (`constexpr`) has no symbol: it is keyed by its qualified name,
    # marked `constant`, and only counted (`extract_compilation_metadata`
    # sets it apart as `global_constants`),
    # and only for a record of the library's own.
    global_vars = Dict{String,Any}()
    global_candidates = Dict{String,Vector{Dict{String,Any}}}()
    for v in library_variables
        constant = get(v, "constant", false)
        constant && !haskey(struct_defs, String(something(get(v, "record", nothing), ""))) && continue
        c_type = resolve_type(v["type"], type_refs)
        julia_type = cpp_to_julia_type(c_type, struct_names, enum_names)
        entry = Dict{String,Any}(
            "name" => v["name"],
            "c_type" => c_type,
            "julia_type" => julia_type,
            "symbol" => v["symbol"],
            "scope" => v["scope"]
        )
        v["accessibility"] == "public" || (entry["accessibility"] = v["accessibility"])
        get(v, "record_member", false) == true && (entry["record_member"] = true)
        constant && (entry["constant"] = true)
        key = constant ? (isempty(v["scope"]) ? v["name"] : v["scope"] * "::" * v["name"]) : v["symbol"]
        push!(get!(() -> Dict{String,Any}[], global_candidates, key), entry)
    end
    for (name, defs) in global_candidates
        global_vars[name] = _canonical_definition(defs)
    end


    # Build typedef resolution table: typedef name -> resolved Julia type. A
    # member typedef's bare name (`value_type`, `size_type`) names one typedef
    # per class, so of several targets the table keeps one by content too.
    typedef_table = Dict{String,String}()
    for offset in die_order
        type_info = type_refs[offset]
        if isa(type_info, Dict) && get(type_info, "kind", nothing) == "typedef"
            td_name = get(type_info, "name", "")
            if !isempty(td_name)
                target_ref = get(type_info, "target", nothing)
                if !isnothing(target_ref)
                    c_type = resolve_type(target_ref, type_refs)
                    julia_type = cpp_to_julia_type(c_type, struct_names, enum_names)
                    if julia_type != "Any"
                        prev = get(typedef_table, td_name, nothing)
                        (prev === nothing || julia_type < prev) && (typedef_table[td_name] = julia_type)
                    end
                end
            end
        end
    end

    # ...and what each typedef name of the library's own names, every target of
    # it (`_type_typedefs`), a number or a pointer as a parameter of it is.
    type_typedefs = _type_typedefs(type_refs, off -> begin
        c = resolve_type(String(off), type_refs)
        startswith(c, "unknown") ? nothing : (c, cpp_to_julia_type(c, struct_names, enum_names))
    end; named)

    # ABI facts for every record a function takes or returns BY VALUE. The
    # Tier-2 thunk needs them for exactly the records `struct_defs` cannot
    # describe: an empty class (no members, so no entry), a filtered toolchain
    # type (`std::string_view`), a record only ever declared here (constructor
    # homing). See `FunctionGen.by_value_crossing`, which is the consumer.
    record_abi = Dict{String,Dict{String,Any}}()
    for (_, info) in return_types
        isa(info, Dict) || continue
        for t in Iterators.flatten(((get(info, "c_type", ""),),
                                    (get(p, "c_type", "") for p in get(info, "parameters", []))))
            name = _by_value_record_name(String(t))
            name === nothing && continue
            facts = get(record_facts, name, nothing)
            facts === nothing || (record_abi[name] = facts)
        end
    end
    # Of a record that is defined here and has no layout, why (`_thunk_trap_msg`).
    for (name, why) in unlaid
        haskey(record_abi, name) && (record_abi[name]["layout_stopped"] = why)
    end
    # A `std::basic_string` the library's surface names (an exported
    # function's return or parameter, a library record's member) that this
    # DWARF only declares: libstdc++ and libc++ declare `extern template class
    # basic_string<char>`, so an optimized unit without constructor homing
    # (`-Xclang -fno-use-ctor-homing`, or one that builds no string under
    # homing) describes the class where it is instantiated, which is the C++
    # runtime, not here. Its layout is the toolchain's, and
    # `_describe_declared_strings!` reads it from a unit of the same compiler
    # and flags; until then the entry says only that, and how to spell it.
    for name in _surface_strings(toolchain_seeds, struct_defs)
        (haskey(record_abi, name) || haskey(record_facts, name)) && continue
        (_key_in(name, toolchain_defs) === nothing && _key_in(name, struct_defs) === nothing) || continue
        sc = _declared_record_scope(name, die_order, type_refs)
        sc === false && continue                                # not a std:: record
        record_abi[name] = Dict{String,Any}("declaration_only" => true,
                                            "spelling" => (sc === nothing ? "std" : sc) * "::" * name)
    end
    # A `std::basic_string` crossed by value: how to read it and end it
    # (`_string_layout`), for GeneratorCpp's decoder (`StdStrings`).
    for name in collect(keys(record_abi))
        startswith(name, "basic_string<") || continue
        entry = Dict{String,Any}(record_abi[name])
        entry["string_layout"] = _string_layout(name, toolchain_defs, struct_defs,
                                                get(destructor_by_name, name, nothing);
                                                byte_size_of = t -> (fk = _key_in(String(t), record_facts);
                                                                     fk === nothing ? nothing :
                                                                     _definition_byte_size(record_facts[fk])),
                                                constructors = get(constructors_by_name, name, String[]),
                                                params_of = sym -> (e = get(return_types, sym, nothing);
                                                                    e === nothing ? nothing :
                                                                    [String(get(q, "c_type", "")) for q in get(e, "parameters", [])]))
        record_abi[name] = entry
    end

    # The constructors each library record declares, with the declaration
    # DIE's facts, for the inline-constructor plan (`_inline_constructor_plan`).
    _record_declared_constructors!(record_abi, struct_defs, constructors_by_name,
                                   record_kind_by_name, declaration_facts)
    # ...and all its member functions, for the inline-method plan.
    _record_declared_constructors!(record_abi, struct_defs, methods_by_name,
                                   record_kind_by_name, declaration_facts; key = "methods")

    _drop_force_helper_records!(struct_defs, record_abi)

    return (return_types, struct_defs, global_vars, typedef_table, record_abi, pointee_records, type_typedefs)
end
