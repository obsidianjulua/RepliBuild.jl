# Compiler/IRFacts.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# Facts read off sources and the linked IR's `define` lines: `noexcept`
# candidates, `nounwind` definitions, `byval` parameters, `thread_local`
# definitions.

"""
    _scan_noexcept_functions(source_files, include_dirs) -> Set{String}

BARE names that appear with a `noexcept` specifier in the sources and the top level
of the include dirs. A candidate set only: see `_nounwind_definitions` for why a
name alone must never route a function, and `extract_compilation_metadata` for the
intersection that does.
"""
function _scan_noexcept_functions(source_files::Vector{String},
                                  include_dirs)::Set{String}
    noexcept_names = Set{String}()

    # Collect all files to scan: source files + headers in include dirs
    files_to_scan = copy(source_files)
    for dir in include_dirs
        isdir(dir) || continue
        for f in readdir(dir, join=true)
            isfile(f) || continue
            if endswith(f, ".h") || endswith(f, ".hpp") || endswith(f, ".hxx")
                push!(files_to_scan, f)
            end
        end
    end

    # Regex: function_name followed by ( ... ) and then noexcept. It also matches
    # `noexcept(false)` and knows nothing about scope, which is why its answer is
    # only a CANDIDATE, confirmed per mangled symbol by `_nounwind_definitions`.
    noexcept_re = r"(\w+)\s*\([^)]*\)\s*(?:const\s*)?noexcept\b"

    for filepath in files_to_scan
        isfile(filepath) || continue
        try
            content = read(filepath, String)
            for m in eachmatch(noexcept_re, content)
                push!(noexcept_names, m.captures[1])
            end
        catch
            # Ignore unreadable files
        end
    end

    return noexcept_names
end

# Whether a `define` line is a function only its own file can call.
_file_local_define(line::AbstractString) = occursin(r"^define (?:internal|private) ", line)

"""
    _externally_defined(ir_files) -> Set{String}

The symbols a file of `ir_files` defines and another file can call, when there
are several files; empty for one. A linked module gives each name to one
function (llvm-link renames the `static` one), but a library linked from
several IR files can hold `define internal @half` in one beside the exported
`@half` of another, and the exported symbol's facts are its own definition's,
as its signature is (`_subprogram_linkages`).
"""
function _externally_defined(ir_files)::Set{String}
    out = Set{String}()
    length(ir_files) > 1 || return out
    for f in ir_files
        isfile(f) || continue
        for line in eachline(f)
            (startswith(line, "define ") && !_file_local_define(line)) || continue
            m = match(r"@(\"(?:[^\"\\]|\\.)*\"|[-a-zA-Z$._][-a-zA-Z$._0-9]*)\(", line)
            m === nothing && continue
            n = String(m.captures[1])
            push!(out, startswith(n, "\"") ?
                  replace(n[2:end-1], r"\\([0-9A-Fa-f]{2})" => h -> string(Char(parse(UInt8, h[2:3], base=16)))) : n)
        end
    end
    return out
end

"""
    _nounwind_definitions(ir_files) -> Set{String}

Symbols DEFINED in `ir_files` whose LLVM function attributes include `nounwind`.
This is what decides whether a C++ function may be called through a plain
`ccall` (Tier 3) instead of an exception-catching thunk (Tier 2).

`nounwind` is the compiler's own answer to the question the router asks: can an
exception leave this function? clang stamps it on every definition declared
`noexcept` (a throw inside one calls `std::terminate` in the callee, as C++
requires, so the call site sees no unwind whichever tier calls it). It also
stamps it on definitions the optimizer PROVES cannot unwind. Either way a plain
`ccall` is exactly as safe as the thunk. It is read from the linked, optimized
module that becomes the `.so`, keyed on the mangled name, so it describes the
code that actually runs.

It confirms `_scan_noexcept_functions`, which on its own did the routing. That
scan regex-matches `name(...) noexcept` in source text and returns BARE names.
Every function sharing a bare name with a noexcept one (`B::get` vs
`A::get() const noexcept`, every constructor of a class with a `noexcept` move
constructor, anything named `size`/`what`/`swap`) was then routed to Tier 3. The regex also matched `noexcept(false)`. A throw through such
a `ccall` has no landing pad, so the process aborted (exit 134). Found by the
2026-09-26 audit.

An attribute group (`#N`) is resolved in the file that defines it: LLVM numbers
groups per module, and a library linked from several IR files (llvm-link
declined to merge, a graph library's per-TU list) has a `#0` in each. One table
across files let the last file's `#0` decide for all of them.

A name is one function's in a linked module, and not across several files: see
`_externally_defined`.
"""
function _nounwind_definitions(ir_files)::Set{String}
    unquote(n) = startswith(n, "\"") ?
        replace(n[2:end-1], r"\\([0-9A-Fa-f]{2})" => h -> string(Char(parse(UInt8, h[2:3], base=16)))) : n
    has_nounwind(attrs) = occursin(r"(?:^|\s)nounwind(?:\s|$)", attrs)

    out = Set{String}()
    external = _externally_defined(ir_files)
    for f in ir_files
        isfile(f) || continue
        # Per file: `#N` names a group of this module only (docstring).
        group_nounwind = Dict{String,Bool}()
        defs = Tuple{String,String,Bool}[]     # (symbol, text after the parameter list, file-local)
        for line in eachline(f)
            if startswith(line, "define ")
                m = match(r"@(\"(?:[^\"\\]|\\.)*\"|[-a-zA-Z$._][-a-zA-Z$._0-9]*)\(", line)
                m === nothing && continue
                # Skip to the parameter list's closing paren: parameter attributes
                # carry parens of their own (`dereferenceable(8)`, `align(16)`),
                # and function attributes only follow the whole list.
                i = m.offset + ncodeunits(m.match)
                depth = 1
                while i <= ncodeunits(line) && depth > 0
                    c = codeunit(line, i)
                    c == UInt8('(') && (depth += 1)
                    c == UInt8(')') && (depth -= 1)
                    i += 1
                end
                push!(defs, (unquote(String(m.captures[1])), line[i:end], _file_local_define(line)))
            elseif startswith(line, "attributes #")
                g = match(r"^attributes (#\d+) = \{(.*)\}", line)
                g === nothing || (group_nounwind[g.captures[1]] = has_nounwind(g.captures[2]))
            end
        end
        for (name, tail, file_local) in defs
            file_local && name in external && continue
            if has_nounwind(tail) || any(r -> get(group_nounwind, r.match, false), eachmatch(r"#\d+", tail))
                push!(out, name)
            end
        end
    end
    return out
end

"""
    _byval_definitions(ir_files) -> Dict{String,Vector{Dict{String,Any}}}

For every symbol DEFINED in `ir_files`, its `byval` parameters in order: the
record each one carries (`"record"`, the LLVM type's name without its
`%struct.`/`%union.`/`%class.` prefix, quotes and the `.N` suffix llvm-link adds
to a duplicate) and the alignment of its stack slot (`"align"`). A definition
with no `byval` parameter maps to an empty list; a function the IR only declares
is absent.

This is the compiler's own answer to where a MEMORY-class record goes when it
is passed by value on SysV: clang stamps `byval(%struct.T) align N` with the
record's alignment, and the X86 backend places the slot at that alignment.
Julia's `ccall` lowering writes no `align` on its `byval`, so the backend uses
the Julia stand-in's (8 for any struct of fields), and a record C aligns to 16
lands one slot early whenever a stack-resident argument precedes it (W2,
2026-10-24). DWARF cannot always say which alignment C used: a `packed` record
whose members happen to sit at their natural offsets, or `#pragma pack(8)`
capping an `__int128` member, has the same DIEs as the unpacked record, and an
alignment only a typedef carries (`typedef struct S T
__attribute__((aligned(16)))`) is not in DWARF at all. The IR attribute is
exact in every one of those cases. GeneratorC matches these against the
record parameters its own classifier calls MEMORY (`_c_byval_facts`), and
passes the record through a type of that alignment where it can
(`_c_byval_param_shape`).

Read from the same `define` lines as `_nounwind_definitions`. A `byval` with
no `align` is not recorded: the function then has no fact, and the generator
falls back to DWARF. Win64 definitions carry no `byval` at all (a record goes
by reference to a copy), so every function there maps to an empty list.
"""
function _byval_definitions(ir_files)::Dict{String,Vector{Dict{String,Any}}}
    unquote(n) = startswith(n, "\"") ?
        replace(n[2:end-1], r"\\([0-9A-Fa-f]{2})" => h -> string(Char(parse(UInt8, h[2:3], base=16)))) : n
    out = Dict{String,Vector{Dict{String,Any}}}()
    external = _externally_defined(ir_files)
    for f in ir_files
        isfile(f) || continue
        for line in eachline(f)
            startswith(line, "define ") || continue
            m = match(r"@(\"(?:[^\"\\]|\\.)*\"|[-a-zA-Z$._][-a-zA-Z$._0-9]*)\(", line)
            m === nothing && continue
            _file_local_define(line) && unquote(String(m.captures[1])) in external && continue
            # The parameter list: from after `@name(` to its matching paren.
            i = m.offset + ncodeunits(m.match)
            start = i
            depth = 1
            while i <= ncodeunits(line) && depth > 0
                c = codeunit(line, i)
                c == UInt8('(') && (depth += 1)
                c == UInt8(')') && (depth -= 1)
                i += 1
            end
            depth == 0 || continue
            params = line[start:i-2]
            facts = Dict{String,Any}[]
            complete = true
            for p in _ir_split_params(params)
                bv = match(r"\bbyval\(", p)
                bv === nothing && continue
                # The type inside `byval(...)`, with its own parens balanced.
                j = bv.offset + ncodeunits(bv.match)
                tstart = j
                d = 1
                while j <= ncodeunits(p) && d > 0
                    c = codeunit(p, j)
                    c == UInt8('(') && (d += 1)
                    c == UInt8(')') && (d -= 1)
                    j += 1
                end
                al = match(r"\balign (\d+)\b", p[j:end])
                if d != 0 || al === nothing
                    complete = false
                    break
                end
                push!(facts, Dict{String,Any}("record" => _ir_record_name(p[tstart:j-2]),
                                              "align" => parse(Int, al.captures[1])))
            end
            complete || continue
            out[unquote(String(m.captures[1]))] = facts
        end
    end
    return out
end

"""
    _thread_local_definitions(ir_files) -> Set{String}

Every variable `ir_files` DEFINE as thread-local with a linkage another
module can name: the compiler's own statement, `@x = thread_local global`
(or `thread_local(initialexec)`, `dso_local`, `hidden`, `linkonce_odr`, …).
A declaration (`external thread_local global`) and a variable the unit keeps
to itself (`internal`, `private`: clang's `__tls_guard`) are not.

Read from the linked IR because it is the same statement on every target.
The symbol table says it on ELF only (`readelf --dyn-syms` types such a
symbol `TLS`; `nm` prints `D` or `B` as for any variable), and DWARF only
where the target can describe a thread-local location (clang writes the
TLS operator on ELF and no location at all on COFF).
"""
function _thread_local_definitions(ir_files)::Set{String}
    unquote(n) = startswith(n, "\"") ?
        replace(n[2:end-1], r"\\([0-9A-Fa-f]{2})" => h -> string(Char(parse(UInt8, h[2:3], base=16)))) : n
    out = Set{String}()
    for f in ir_files
        isfile(f) || continue
        for line in eachline(f)
            startswith(line, "@") || continue
            m = match(r"^@(\"(?:[^\"\\]|\\.)*\"|[-a-zA-Z$._][-a-zA-Z$._0-9]*) = ((?:[a-z_]+(?:\([a-z]+\))? )*?)thread_local(?:\([a-z]+\))? (?:[a-z_]+ )*?(?:global|constant) ", line)
            m === nothing && continue
            head = split(m.captures[2])
            any(w -> w in ("internal", "private", "external", "extern_weak", "available_externally"), head) && continue
            push!(out, unquote(String(m.captures[1])))
        end
    end
    return out
end

# The record an LLVM struct type name spells: `%struct.D4A` is `D4A`,
# `%struct.state.3` (llvm-link's rename of a duplicate) is `state`,
# `%"class.ns::T"` is `ns::T`, and `%union.U` is `U`. Anything else (an
# anonymous literal `{ i64, i64 }`, an array) is returned as written.
function _ir_record_name(t::AbstractString)::String
    s = String(strip(t))
    startswith(s, "%") || return s
    s = s[2:end]
    if startswith(s, "\"") && endswith(s, "\"")
        s = s[2:end-1]
    end
    s = replace(s, r"^(?:struct|union|class)\." => "")
    return replace(s, r"\.\d+$" => "")
end

# Split an LLVM `define` line's parameter list on the commas between
# parameters: those at bracket depth 0, counting `(`/`[`/`{`/`<` and their
# closers. An attribute's argument (`byval(%struct.T)`, `dereferenceable(8)`)
# and a literal type (`{ i64, i64 }`, `<2 x double>`) carry commas of their own.
function _ir_split_params(s::AbstractString)::Vector{String}
    out = String[]
    depth = 0
    buf = IOBuffer()
    for c in s
        if c in ('(', '[', '{', '<')
            depth += 1
        elseif c in (')', ']', '}', '>')
            depth -= 1
        end
        if c == ',' && depth == 0
            push!(out, String(take!(buf)))
        else
            write(buf, c)
        end
    end
    push!(out, String(take!(buf)))
    return out
end
