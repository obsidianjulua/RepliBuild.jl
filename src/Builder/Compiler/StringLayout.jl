# Compiler/StringLayout.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# `std::basic_string`: its layout, constructor and destructor as the DWARF gives
# them, and the probe unit for a string the library only declares.

"""
    _string_constructor(constructors, params_of) -> Union{Nothing,Tuple{String,Bool}}

Of a `basic_string`'s declared constructors (their `C4`/`C1`/`C2` linkage
names), the one that builds from a character pointer and a length:
`(const CharT*, size_type)` (some libc++ releases declare it), else
`(const CharT*, size_type, const allocator&)` (libstdc++ declares only this,
and so does libc++ 23, ABI-tagged; the allocator is an empty class, so the
caller passes a byte). `params_of` gives a linkage name's parameter C types as
the DWARF declares them, `this` first, or `nothing`. The symbol as declared
(`C4`, the unified spelling the DWARF carries, or a variant); the wrapper
spells the complete-object `C1` (`_complete_object_constructor`), and whether
it can find that symbol at all is `_mark_string_constructors!`'s question.
`(symbol, takes_allocator)`, or `nothing` when the record declares neither.
"""
function _string_constructor(constructors::AbstractVector, params_of)
    is_char_ptr(t) = (s = strip(replace(String(t), r"\bconst\b" => "")); occursin(r"^(?:char|wchar_t|char(?:8|16|32)_t)\s*\*$", s))
    is_size(t) = strip(String(t)) in ("size_t", "size_type", "unsigned long", "unsigned long long", "unsigned int",
                                      "unsigned long int", "unsigned", "uint64_t", "uint32_t", "std::size_t")
    is_alloc(t) = (s = strip(String(t)); occursin(r"^const\s+allocator<.*>\s*&$", s) || occursin(r"allocator<.*>\s*const\s*&$", s))
    with_alloc = nothing
    for sym in constructors
        ps = params_of(String(sym))
        ps === nothing && continue
        args = length(ps) >= 1 ? ps[2:end] : ps          # drop `this`
        if length(args) == 2 && is_char_ptr(args[1]) && is_size(args[2])
            return (String(sym), false)
        elseif length(args) == 3 && is_char_ptr(args[1]) && is_size(args[2]) && is_alloc(args[3])
            with_alloc === nothing && (with_alloc = (String(sym), true))
        end
    end
    return with_alloc
end

"""
    _mark_string_constructors!(record_abi, resolve) -> record_abi

On every `string_layout` with a recorded constructor, `constructor_bound`:
whether a generated wrapper finds that constructor's complete-object variant
(`_complete_object_constructor`), as `resolve(names)` answers
(`_resolves_for_wrapper`: the library's own handle, then the C++ runtime).
libstdc++ exports its `basic_string` constructors, so on a libstdc++ host
this is `true` and the wrapper calls the constructor by its symbol. libc++
keeps that constructor out of its ABI (`_LIBCPP_HIDE_FROM_ABI`: an inline,
ABI-tagged member every binary compiles for itself, which `libc++.dll` does
not export), so there it is `false`, and the build compiles a function that
builds one into the library (`OwnershipUnit.string_keys`,
`replibuild_own_string_<n>`). Left out where no constructor is recorded and
where `resolve` could not look (`nothing`): the wrapper then does what it did.
"""
function _mark_string_constructors!(record_abi::AbstractDict, resolve)
    wanted = Dict{String,String}()          # key => the C1 a wrapper would call
    for key in sort!(collect(String, keys(record_abi)))
        entry = record_abi[key]
        entry isa AbstractDict || continue
        lay = get(entry, "string_layout", nothing)
        lay isa AbstractDict || continue
        c = get(lay, "constructor", nothing)
        c isa AbstractString || continue
        wanted[key] = _complete_object_constructor(c)
    end
    isempty(wanted) && return record_abi
    found = resolve(sort!(unique(collect(values(wanted)))))
    found === nothing && return record_abi
    for (key, c1) in wanted
        record_abi[key]["string_layout"]["constructor_bound"] = c1 in found
    end
    return record_abi
end

"""
    _string_layout(name, toolchain_defs, struct_defs, destructor) -> Dict

What a Julia caller needs to read a `std::basic_string` returned by value and to
end it, from the record's own DWARF: `"leaves"`, every member at depth with its
dotted `path` (`_M_dataplus._M_p`), `c_type`, absolute `offset` in bytes (or,
for a bitfield, `bit_size` and absolute `data_bit_offset`), through nested
records, unions and non-empty bases; `"char_type"`, the first template type
argument; `"destructor"`, the linkage name of the destructor declared in the
record (clang's unified `D4`, as written), or `nothing`. A part that cannot be
walked (a virtual base, a record with no definition that is not one empty
byte, nesting past 12) leaves
`"leaves"` empty and says why in `"unread"`, and the generator keeps the
stand-in. Which leaves mean what is the reader's business
(`StdStrings.string_reader`), not the build's: libstdc++ and libc++ spell the
string differently, and a layout this does not recognise must be refused
there, not guessed here.
"""
function _string_layout(name::AbstractString, toolchain_defs::AbstractDict, struct_defs::AbstractDict,
                        destructor::Union{Nothing,AbstractString}; byte_size_of = t -> nothing,
                        constructors::AbstractVector = String[], params_of = sym -> nothing)
    lookup(t) = (k = _key_in(String(t), toolchain_defs); k !== nothing ? toolchain_defs[k] :
                 (k2 = _key_in(String(t), struct_defs); k2 === nothing ? nothing : struct_defs[k2]))
    out = Dict{String,Any}("leaves" => Any[], "destructor" => destructor, "char_type" => nothing)
    # The constructor a Julia `String` is built into a slot with, for a
    # parameter (`StdStrings.string_arg`); `nothing` when the record declares
    # none of that shape, and the wrapper then keeps the stand-in.
    ctor = _string_constructor(constructors, params_of)
    out["constructor"] = ctor === nothing ? nothing : ctor[1]
    out["constructor_allocator"] = ctor === nothing ? nothing : ctor[2]
    def = lookup(name)
    if def === nothing
        out["unread"] = "no definition of `$(name)` in the DWARF"
        return out
    end
    for tp in get(def, "template_params", ())
        if get(tp, "kind", "") == "type"
            out["char_type"] = String(get(tp, "type", ""))
            break
        end
    end
    off(v) = v isa Integer ? Int(v) : (s = string(v); startswith(s, "0x") ? parse(Int, s[3:end]; base = 16) : parse(Int, s))
    leaves = Any[]
    reason = Ref{Union{Nothing,String}}(nothing)
    function walk(d, base::Int, prefix::String, depth::Int)
        depth > 12 && (reason[] = "nesting deeper than 12 in `$(name)`"; return false)
        for m in get(d, "members", ())
            mname = String(get(m, "name", ""))
            o = get(m, "offset", nothing)
            if o === nothing
                haskey(m, "data_bit_offset") || continue          # a static: no storage
                push!(leaves, Dict{String,Any}("path" => prefix * mname, "c_type" => String(get(m, "c_type", "")),
                                               "bit_size" => m["bit_size"],
                                               "data_bit_offset" => 8base + Int(m["data_bit_offset"])))
                continue
            end
            at = base + off(o)
            ct = String(get(m, "c_type", ""))
            held = strip(replace(ct, r"^(?:(?:const|volatile)\s+)+" => ""))
            sub = (occursin(r"[*&\[]", _outside_template_args(held)) ? nothing : lookup(held))
            if sub !== nothing && haskey(sub, "members")
                walk(sub, at, prefix * mname * ".", depth + 1) || return false
            else
                push!(leaves, Dict{String,Any}("path" => prefix * mname, "c_type" => ct, "offset" => at,
                                               "size" => get(m, "size", 0)))
            end
        end
        # A record its own members cover whole takes no byte from a base, and
        # nothing under that base is walked: base and member subobjects never
        # overlap. `_Alloc_hider` is one (its `_M_p` is all of it). Its base is
        # the string's allocator, which without constructor homing can be a
        # class over a base only declared (`Arena<char> : std::allocator<char>`,
        # the runtime's instantiation of `allocator<char>` being `extern`), and
        # every string's `_Alloc_hider` is one bare name, so the definition read
        # here may be another string's: walked into, that base refused every
        # string of the library (2026-12-12).
        _members_cover_record(d) && return true
        for b in get(d, "base_classes", ())
            get(b, "empty", false) == true && continue
            bt = String(get(b, "type", ""))
            get(b, "virtual", false) == true && (reason[] = "virtual base `$(bt)`"; return false)
            bd = lookup(bt)
            # No definition and one byte: no data member (one would have given
            # it a definition), so an empty base, whatever it derives from
            # (`allocator<char>` over `__new_allocator<char>`). No definition
            # and no size either (libstdc++ declares `extern template class
            # allocator<char>`, and clang then emits it as a declaration-only
            # DIE under some header versions: Ubuntu 24.04's libstdc++ 13,
            # 2026-11-14): the base contributes no bytes when the derived
            # record's own members already cover its whole byte_size, since
            # base and member subobjects never overlap. A base the members
            # leave room for may carry data we cannot see, and stays a refusal.
            bd === nothing && byte_size_of(bt) == 1 && continue
            bd === nothing && _members_cover_record(d) && continue
            bd === nothing && (reason[] = "base `$(bt)` has no definition and `$(name)`'s members leave room for it"; return false)
            walk(bd, base + off(get(b, "offset", 0)), prefix, depth + 1) || return false
        end
        return true
    end
    if walk(def, 0, "", 0)
        out["leaves"] = leaves
    else
        out["unread"] = something(reason[], "unreadable")
    end
    return out
end

"""
    _string_record_named(c_type) -> Union{String,Nothing}

The `basic_string<…>` record a C type names by value or by reference (an
array of them included, for a member), by its DWARF name without scope;
`nothing` for anything else, a pointer to one included (an address nothing
reads as text).
"""
function _string_record_named(c_type::AbstractString)
    t = strip(String(c_type))
    t = replace(t, r"\s*&&?$" => "")
    t = replace(t, r"(?:\[\d*\])+$" => "")
    t = replace(t, r"^(?:(?:const|volatile)\s+)+" => "")
    t = strip(replace(t, r"(?:\s+(?:const|volatile))+$" => ""))
    occursin(r"[*&(\[]", _outside_template_args(t)) && return nothing
    m = match(r"^(?:[A-Za-z_]\w*::)*(basic_string<.*>)$", t)
    return m === nothing ? nothing : String(m.captures[1])
end

"""
    _surface_strings(seeds, struct_defs) -> Vector{String}

The `basic_string<…>` records the library's surface names (`seeds`: the
C types of the exported functions' returns and parameters and of the exported
variables; and every member of a record in `struct_defs`), by value or by
reference (`_string_record_named`). Sorted.
"""
function _surface_strings(seeds, struct_defs::AbstractDict)::Vector{String}
    out = Set{String}()
    named(t) = (n = _string_record_named(String(t)); n === nothing || push!(out, n))
    foreach(named, seeds)
    for d in values(struct_defs)
        d isa AbstractDict || continue
        for m in get(d, "members", ())
            m isa AbstractDict && named(get(m, "c_type", ""))
        end
    end
    return sort!(collect(out))
end

"""
    _declared_record_scope(name, die_order, type_refs) -> Union{String,Nothing,Bool}

The scope of the first record DIE named `name` (`"std::__cxx11"`, `"std::__1"`,
`"std"`), `nothing` where it is not known, and `false` for one outside `std`:
a library's own record is described where the library defines it, never by
the toolchain.
"""
function _declared_record_scope(name::AbstractString, die_order, type_refs::AbstractDict)
    for off in die_order
        ti = get(type_refs, off, nothing)
        ti isa AbstractDict || continue
        get(ti, "kind", nothing) in ("struct", "class") || continue
        get(ti, "name", nothing) == name || continue
        sc = _stated_scope(ti, type_refs)
        sc === nothing && return nothing
        return (sc == "std" || startswith(sc, "std::")) ? String(sc) : false
    end
    return nothing
end

"The unit `_string_probe` compiles: `<string>`, and one function taking each of `spellings` by value."
_string_probe_text(spellings) =
    "#include <string>\n" *
    join(("void replibuild_string_probe_$(i - 1)($s) {}\n" for (i, s) in enumerate(spellings)), "")

const _STRING_PROBES = Dict{String,Any}()
const _STRING_PROBES_LOCK = ReentrantLock()

"""
    _string_probe(config, spellings) -> (record_abi or nothing, reason)

The toolchain's own description of the `std::basic_string` types `spellings`
name: a unit that includes `<string>` and takes each by value, compiled and
linked with the compiler (`clang++` through the toolchain environment, as the
library's C++ is), `[compile]` flags, include directories and defines the
library was built with, plus `-g -fstandalone-debug`, so that the class is
described in full whatever the project's debug-info flags say; its DWARF is
read by the reader that reads the library's (`extract_dwarf_return_types`),
and the `record_abi` that gives is the answer. Nothing of it is linked into the
library. The same unit and command give the same answer, so one is kept per
process. `nothing` with the compiler's first error line, or what went wrong,
when it gives no answer.
"""
function _string_probe(config::RepliBuildConfig, spellings::AbstractVector{<:AbstractString})
    text = _string_probe_text(spellings)
    flags = vcat(get_compile_flags(config), ["-I$dir" for dir in get_include_dirs(config)],
                 ["-D$k=$v" for (k, v) in config.compile.defines],
                 ["-g", "-fstandalone-debug"], Sys.iswindows() ? String[] : ["-fPIC"], ["-shared"])
    # Which `clang++` runs follows the toolchain environment, so it is part of the key.
    key = join(vcat(flags, get(ENV, "LLVM_CONFIG", ""), get(ENV, "PATH", ""), text), '\0')
    lock(_STRING_PROBES_LOCK) do
        haskey(_STRING_PROBES, key) && return _STRING_PROBES[key]
        result = try
            mktempdir() do dir
                src = joinpath(dir, "replibuild_string_probe.cpp")
                write(src, text)
                lib = joinpath(dir, "libreplibuild_string_probe." * Libdl.dlext)
                (out, code) = BuildBridge.execute("clang++", vcat(flags, ["-o", lib, src]))
                if code != 0 || !isfile(lib)
                    first_error = something(findfirst(l -> occursin("error", l), split(out, '\n')), 0)
                    (nothing, "the probe unit did not build" *
                              (first_error == 0 ? "" : ": " * strip(split(out, '\n')[first_error])))
                else
                    (extract_dwarf_return_types(lib)[5], "")
                end
            end
        catch e
            (nothing, "the probe unit could not be read: " * first(sprint(showerror, e), 200))
        end
        _STRING_PROBES[key] = result
        return result
    end
end

"""
    _describe_declared_strings!(config, record_abi, struct_defs; probe = _string_probe) -> Vector{String}

Gives every `std::basic_string` the library's DWARF only declares
(`record_abi` entries `parse_dwarf_dump` marks `declaration_only`) the entry a
definition gives, from the toolchain's description of the type (`probe`, which
is `_string_probe`): its record facts and its `string_layout`, the reader's
leaves, character type, constructor and destructor. A member of a library
record that holds one by value (or an array of them), which the DWARF could not
size, takes its size. The placeholders are removed either way, so a type no
answer describes is what it was before, and the build says so in one line: its
crossings keep their bytes. Returns the names described.
"""
function _describe_declared_strings!(config, record_abi::AbstractDict,
                                     struct_defs::AbstractDict; probe = _string_probe)::Vector{String}
    wanted = sort!([String(k) for (k, v) in record_abi
                    if v isa AbstractDict && get(v, "declaration_only", false) == true])
    isempty(wanted) && return String[]
    spellings = [String(record_abi[k]["spelling"]) for k in wanted]
    foreach(k -> delete!(record_abi, k), wanted)
    (answer, why) = probe(config, spellings)
    described = String[]
    for k in wanted
        e = answer === nothing ? nothing : get(answer, k, nothing)
        e isa AbstractDict || continue
        lay = get(e, "string_layout", nothing)
        (lay isa AbstractDict && !isempty(get(lay, "leaves", ()))) || continue
        bytes = _definition_byte_size(e)
        bytes isa Integer && bytes > 0 || continue
        record_abi[k] = Dict{String,Any}(e)
        for d in values(struct_defs)
            d isa AbstractDict || continue
            for m in get(d, "members", ())
                (m isa AbstractDict && get(m, "size", 0) == 0) || continue
                ct = strip(replace(String(get(m, "c_type", "")), r"^(?:(?:const|volatile)\s+)+" => ""))
                am = match(r"^(.*?)((?:\[\d+\])*)$", ct)
                strip(am.captures[1]) == k || continue
                dims = [parse(Int, x.captures[1]) for x in eachmatch(r"\[(\d+)\]", am.captures[2])]
                m["size"] = bytes * prod(dims; init = 1)
            end
        end
        push!(described, k)
    end
    left = setdiff(wanted, described)
    isempty(described) ||
        println("  metadata: ", join(described, ", "), " only declared in this library's DWARF; ",
                "described by the toolchain (a unit of its compiler and flags, with -fstandalone-debug)")
    isempty(left) ||
        println("  metadata: ", join(left, ", "), " only declared in this library's DWARF, and ",
                isempty(why) ? "the toolchain's unit did not describe it" : why,
                ": its returns, parameters and members are not text")
    return described
end
