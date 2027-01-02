#!/usr/bin/env julia

# Focus: ABI Compiler/Generator

module RepliBuild

using TOML
using JSON
# Re-exposed as `RepliBuild.SHA` for generated wrappers: their build-identity
# check hashes the library beside them, and a wrapper vendored into a consumer
# package cannot `using SHA` unless that package declares it as a dep. Routing
# through RepliBuild — which the wrapper already imports — keeps the consumer's
# Project.toml untouched.
import SHA

# Version — DERIVED from Project.toml, never a second literal.
#
# These were two independent literals that nothing reconciled, so a release
# could ship with `Project.toml` saying one version and `RepliBuild.VERSION`
# saying another. That is not cosmetic: `VERSION` feeds `_generator_fingerprint`
# (which gates the registry build cache, so a stale-codegen wrapper would be
# served rather than rebuilt) and the `BUILD_GENERATOR` stamped into every
# emitted wrapper. Both would have been confidently wrong.
#
# `include_dependency` makes an edit to Project.toml invalidate this module's
# precompile cache — without it the old version stays baked into the `.ji`.
const _PROJECT_TOML = joinpath(dirname(@__DIR__), "Project.toml")
include_dependency(_PROJECT_TOML)
const VERSION = VersionNumber(TOML.parsefile(_PROJECT_TOML)["version"])

# Stable path constants — modules use these instead of @__DIR__ so file moves don't break paths
const PROJECT_ROOT = dirname(@__DIR__)
const SRC_DIR = @__DIR__

"""
    C_LONG_MLIR

The MLIR integer type for C's `long`: `i32` on Windows, `i64` everywhere else.

C's `long` is the one integer whose width is not settled by the word size.
Win64 is LLP64 — `long` is 32 bits while pointers and `long long` are 64 —
and every Unix64 target is LP64, where `long` is 64. `int`, `long long`,
`size_t` and the fixed-width spellings are the same on both and are NOT
routed through here.

Defined at package level for the same reason INTERNAL_TYPE_BLOCKLIST is: the
fact is needed on both sides of the tier boundary. `Wrapper` already gets this
right for free, because it emits Julia's `Clong`, which is Int32 on Windows and
Int64 elsewhere. The `IRGen` producers hardcoded `i64` and had no such luck, so
on Windows a `long` argument was passed as 64 bits into a thunk whose C side
reads 32 — the silent kind of wrong, wrong values rather than a crash.

`test/test_llp64_widths.jl` asserts the two tiers still agree.
"""
const C_LONG_MLIR = Sys.iswindows() ? "i32" : "i64"

"""
    C_WCHAR_MLIR

The MLIR integer type for C's `wchar_t`: `i16` on Windows, `i32` elsewhere.

Win64 `wchar_t` is UTF-16 (2 bytes); Unix is UTF-32 (4 bytes). Julia's
`Cwchar_t` already follows the host, so the wrapper side is right for free.
The IRGen producers and the DWARF size table have to match it the same way
`C_LONG_MLIR` matches `Clong`.
"""
const C_WCHAR_MLIR = Sys.iswindows() ? "i16" : "i32"

"""
    C_LONG_DOUBLE_MLIR

The MLIR floating type for C's `long double`: `f80` (x87 extended precision,
10 bytes stored and 16 allocated) on x86-64, `f128` (IEEE quad) on AArch64.
A thunk body spelling an x87 type on an AArch64 host would ask the backend
for a type it has no registers for.
"""
const C_LONG_DOUBLE_MLIR = Sys.ARCH === :aarch64 ? "f128" : "f80"

"""
    host_record_abi() -> :sysv | :win64 | :aapcs64

The convention a by-value record crosses a call in on this host: x86-64 SysV
on Linux x86-64, Microsoft x64 on Windows, AAPCS64 on Linux AArch64. RepliBuild
builds for its host (the thunks it JITs and the `ccall`s it emits run in this
process), so the host decides it, and `__init__` refuses every host this does
not name. Every classifier takes the answer as an `abi` argument, so a test
can ask for any convention on any host; this is the one place the host is
read. `GeneratorC._c_record_abi` and the thunk generator's statements
(`FunctionGen.generate_function_thunks`) both default to it.
"""
const _HOST_RECORD_ABI = Sys.iswindows() ? :win64 : Sys.ARCH === :aarch64 ? :aapcs64 : :sysv
host_record_abi() = _HOST_RECORD_ABI

"""
    INTERNAL_TYPE_BLOCKLIST

Compiler and libc internals that leak through DWARF and must never reach a
generated artifact — not a wrapper's type declarations, not its export list,
and not the thunks the JIT compiles.

Defined at package level rather than inside `Wrapper` because `IRGen` loads
FIRST and needs the same screen. It was Wrapper-local when only the wrapper
screened types, and the array-view thunk producer — added later, in IRGen —
consequently emitted accessors for `_IO_FILE` members that no wrapper would ever
declare a type for, let alone call.
"""
const INTERNAL_TYPE_BLOCKLIST = Set([
    "__va_list_tag", "__mbstate_t", "__loadu_pd", "__storeu_pd",
    "__loadu_ps", "__storeu_ps", "__loadu_si128", "__storeu_si128",
    "_va_list_tag", "_mbstate_t", "_loadu_pd", "_storeu_pd",
    "_loadu_ps", "_storeu_ps",
    "ldiv_t", "lldiv_t", "div_t", "max_align_t", "imaxdiv_t",
    "_IO_FILE", "_IO_marker", "_IO_codecvt", "_IO_wide_data",
    # The same libc internals under the Windows CRT, which spells all of them
    # differently. `FILE` is `struct _iobuf` here, not `struct _IO_FILE`, so a
    # list naming only the glibc spellings screens nothing on Windows: a
    # `FILE**` parameter came out as `Ptr{Ptr{_iobuf}}`, `_iobuf` was declared
    # as a one-field struct and EXPORTED into the wrapper's API surface, and a
    # caller passing the documented `Ref{Ptr{Cvoid}}` could not convert to it.
    # The glibc entries above have covered this since the FILE class was first
    # found; these are the missing half of the same fact.
    "_iobuf",
    "__crt_locale_data", "__crt_locale_pointers", "__crt_multibyte_data",
    "_Mbstatet", "localeinfo_struct", "threadlocaleinfostruct",
    "threadmbcinfostruct", "tagLC_ID", "lconv",
])

"""
    stl_container_size(c_type) -> Int

The x86-64 SysV byte size of an STL container spelled `c_type`, or 0 when it
is not one of the containers RepliBuild handles as a container (pointer in,
byte blob out). `TypeUtils.get_stl_container_size` and TypesCpp's are this
function.

THIS IS THE ONE TABLE. It lived in IRGen's TypeUtils, the layer both Wrapper
and IRGen reach, until the Builder needed it too: `parse_dwarf_dump` keeps the
layout of a toolchain record reached by value, and a container must stay on
its own path there as well. The Builder loads first, so the table is here.
TypesCpp and TypeUtils had drifted twice before they shared one copy (a
`string_view` match, and an unordered-before-map ordering).
"""
function stl_container_size(c_type::AbstractString)::Int
    clean = strip(replace(c_type, r"^(const|struct|class|union)\b" => ""))
    clean = strip(replace(clean, r"[*&]+$" => ""))

    # Bare (std::-stripped) spellings require `<` — DWARF drops the namespace but
    # keeps the template arguments, so a bare `string` is not a container name.
    if _stl_name_match(clean, "std::vector") || startswith(clean, "vector<")
        # `vector<bool>` is the bit-packed specialization: two bit iterators
        # and a pointer in libstdc++, 40 bytes. A container's by-value size is
        # the DWARF's wherever a build recorded it
        # (`FunctionGen.stl_value_bytes`); this table is for metadata with no
        # such fact, and must never be smaller than the object: sized as a
        # `vector<T>`, a returned `vector<bool>` overran its buffer.
        return occursin(r"^(?:std::)?vector<\s*bool\s*[,>]", clean) ? 40 : 24
    elseif _stl_name_match(clean, "std::basic_string") || _stl_name_match(clean, "std::string") || startswith(clean, "basic_string<")
        return 32  # libstdc++ SSO string is 32 bytes on 64-bit
    elseif _stl_name_match(clean, "std::shared_ptr") || startswith(clean, "shared_ptr<")
        return 16
    elseif _stl_name_match(clean, "std::unique_ptr") || startswith(clean, "unique_ptr<")
        return 8
    elseif _stl_name_match(clean, "std::unordered_map") || startswith(clean, "unordered_map<") || _stl_name_match(clean, "std::unordered_set") || startswith(clean, "unordered_set<")
        return 56  # hashtable
    elseif _stl_name_match(clean, "std::map") || startswith(clean, "map<") || _stl_name_match(clean, "std::set") || startswith(clean, "set<")
        return 48  # rb_tree
    elseif _stl_name_match(clean, "std::list") || startswith(clean, "list<")
        return 24
    elseif _stl_name_match(clean, "std::deque") || startswith(clean, "deque<")
        return 80
    end
    return 0
end

"""
    _scope_suffixes(name) -> Vector{String}

`name` plus each suffix obtained by dropping leading `::`-separated scopes,
longest first. Separators inside `<>` are ignored, so
`A::B<C::D>` yields `["A::B<C::D>", "B<C::D>"]` — not a cut at `C::D`.

Defined at package level because the Builder (`parse_dwarf_dump` keeps a
toolchain record by its bare DWARF name), IRGen and both generators look
records up by it.
"""
function _scope_suffixes(name::AbstractString)::Vector{String}
    out = String[String(name)]
    depth = 0
    i = 1
    n = lastindex(name)
    while i < n
        c = name[i]
        if c == '<'
            depth += 1
        elseif c == '>'
            depth = max(0, depth - 1)
        elseif depth == 0 && c == ':' && name[i+1] == ':'
            push!(out, String(name[i+2:end]))
            i += 1
        end
        i += 1
    end
    return out
end

"""
    _outside_template_args(t) -> String

`t` with every balanced `<…>` removed: the type's own declarators, without its
template arguments'. A test for a pointer, reference, function or array
spelling reads this, never `t`, or a `*` or `&` inside the arguments makes a
record look like a pointer: `pair<key_value_pair *, bool>` and Boost.System's
`result<value &, error_code>` were `:direct`, so the thunk returned the 16-byte
pair in a register and the Julia stub spelled it `Ptr{Cvoid}`. On Win64 that
return needs a hidden pointer, and the callee read `this` from the next
register: `boost::json::object::emplace<int>` was an access violation
(2026-11-01). `pair<int*, bool>*` keeps its own `*` and stays a pointer.

Defined at package level because the Builder asks it too: whether a toolchain
record holds a member by value (`Compiler._promote_toolchain_records!`).
StructGen has its own `_outside_template_args`, a different function (it keeps
the `<>` and answers `nothing` without one).
"""
function _outside_template_args(t::AbstractString)::String
    depth = 0
    io = IOBuffer()
    for c in t
        if c == '<'
            depth += 1
        elseif c == '>'
            depth = max(0, depth - 1)
        elseif depth == 0
            write(io, c)
        end
    end
    return String(take!(io))
end

# How clang spells a type with no name: `(lambda at <file>:<line>:<col>)`,
# `(unnamed struct at …)`, `(anonymous union at …)`. The file is spelled as the
# compile was given it, an absolute path.
const _UNNAMED_TYPE_PLACE = r"\((lambda|(?:unnamed|anonymous)(?: \w+)?) at (.*?):(\d+):(\d+)\)"

"""
    _names_unnamed_type(name) -> Bool

Whether a C++ type's spelling holds a type that has no name, spelled by where it
is declared (`Guard<(lambda at /a/b.cpp:3:7)>`).
"""
_names_unnamed_type(name::AbstractString)::Bool = occursin(" at ", name) && occursin(_UNNAMED_TYPE_PLACE, name)

"""
    _place_files(names) -> Dict{String,String}

For the files the unnamed types in `names` are declared in, what each is called
in a Julia name where its own name does not tell it from another
(`a/util.cpp` and `b/util.cpp`): its path below the directory they share. Files
whose own name is enough are not in it.
"""
function _place_files(names)::Dict{String,String}
    same_name = Dict{String,Set{String}}()
    for n in names
        _names_unnamed_type(n) || continue
        for m in eachmatch(_UNNAMED_TYPE_PLACE, n)
            file = String(m.captures[2])
            push!(get!(() -> Set{String}(), same_name, String(last(split(file, r"[/\\]")))), file)
        end
    end
    out = Dict{String,String}()
    for files in values(same_name)
        length(files) > 1 || continue
        parts = Dict(f => split(f, r"[/\\]") for f in files)
        shared = 0
        while all(p -> length(p) > shared + 1, values(parts)) && allequal(p[shared + 1] for p in values(parts))
            shared += 1
        end
        for (f, p) in parts
            out[f] = join(p[shared+1:end], "/")
        end
    end
    return out
end

"""
    _without_directories(name, files = Dict()) -> String

`name` with each unnamed type's file spelled without its directory, or as
`files` (`_place_files`) calls it. A Julia name made of the whole path was
another name in every checkout (llama.cpp, 2026-12-31).

At package level because the build names an unnamed member's type after its
parent (`Compiler.parse_dwarf_dump`), and the wrap every other type.
"""
function _without_directories(name::AbstractString,
                              files::AbstractDict = Dict{String,String}())::String
    _names_unnamed_type(name) || return String(name)
    return replace(String(name), _UNNAMED_TYPE_PLACE => function (s)
        kind, file, line, col = match(_UNNAMED_TYPE_PLACE, s).captures
        return "($kind at $(get(() -> last(split(file, r"[/\\]")), files, String(file))):$line:$col)"
    end)
end

"""
    _glob_to_regex(pattern) -> Regex

Compile one `[wrap] exclude_symbols` glob into an anchored `Regex`.

`*` and `?` are the wildcards; EVERY other regex metacharacter is escaped.
That escaping is the point. These patterns are written by reading `nm` output,
where a literal `*` never appears in a symbol but `(`, `)`, `+`, `.` and `[`
appear constantly — `operator+`, `foo(int const&)`, `std::vector<int>`. Treating
the input as a regex would silently reinterpret those: `operator+` would compile
to "one or more `operator`" and match nothing, and the user would see an empty
filter with no error to read. Anchored at both ends so a pattern names a whole
symbol, not a substring of one — `vk` must not take out `vkontakte_init`.
"""
function _glob_to_regex(pattern::AbstractString)::Regex
    io = IOBuffer()
    print(io, '^')
    for c in pattern
        if c == '*'
            print(io, ".*")
        elseif c == '?'
            print(io, '.')
        elseif c in ('.', '^', '$', '|', '(', ')', '[', ']', '{', '}', '+', '\\', '/', '-', '&', '!', '<', '>', '#', '=', ':', ',', '~', '@', '%', '"', '\'', '`', ' ')
            print(io, '\\', c)
        else
            print(io, c)
        end
    end
    print(io, '$')
    return Regex(String(take!(io)))
end

"""
    _glob_matcher(patterns) -> (matches, hit)

Compile `patterns` once and return a `matches(name)::Bool` predicate plus the
per-pattern hit counter it updates. Shared by the two wrap paths so both spell
"does this symbol match" identically and both can report stale patterns.

`matches` tests EVERY pattern rather than short-circuiting on the first hit:
the counter has to be complete for the unmatched-pattern check downstream to
mean anything, and stopping early would let a pattern look stale purely because
a broader one happened to be listed before it.

Defined at package level because the Builder asks it too: a symbol `[wrap]
exclude_symbols` drops seeds no toolchain record
(`Compiler._without_excluded_symbols`).
"""
function _glob_matcher(patterns::Vector{String})
    regexes = [(p, _glob_to_regex(p)) for p in patterns]
    hit = Dict{String,Int}(p => 0 for p in patterns)
    matches = function (name)
        name isa AbstractString || return false
        matched = false
        for (p, re) in regexes
            if occursin(re, name)
                hit[p] += 1
                matched = true
            end
        end
        return matched
    end
    return (matches, hit)
end

# Match an STL type name with word-boundary awareness: `clean` equals `prefix`,
# or is `prefix` followed by `<` or a space. Without this, `startswith` makes
# `std::string_view` match `std::string` and answer 32 — while the wrapper side
# (TypesCpp `is_stl_container_type`) correctly says "not a container, size 0".
# FunctionGen would then emit a 32-byte blob thunk for a buffer the wrapper does
# not treat as one: thunk and wrapper disagreeing about a buffer, which is the
# ImGui receiver-miss shape.
function _stl_name_match(clean::AbstractString, prefix::AbstractString)::Bool
    startswith(clean, prefix) || return false
    ncodeunits(clean) == ncodeunits(prefix) && return true
    c = clean[ncodeunits(prefix) + 1]
    return c == '<' || c == ' '
end

# RepliBuild targets Linux (ELF/.so) and Windows (PE/.dll, x86_64-w64-windows-gnu).
#
# The gate admits a kernel only once the pipeline's format assumptions hold for
# it. What made Linux special was never the kernel — it was four assumptions:
# a shared library the loader accepts, DWARF debug info, a GNU-dialect DWARF
# dumper, and an LLVM layout to compile against. Windows/mingw satisfies all
# four: clang emits DWARF into PE, and GNU `objdump` reads PE while printing
# byte-identically to `readelf` (both print from binutils' dwarf.c), so the
# readelf-format parser in Compiler/ParseDwarfDump.jl needs no second dialect.
#
# Linux AArch64 satisfies the same four, and its calling convention is the
# third one the classifiers know (AAPCS64: `host_record_abi`, JLCSPasses.cpp's
# `AbiTarget::AAPCS64`). macOS stays unsupported for a real reason, not an
# untested one: Mach-O keeps DWARF out of the dylib (a `.dSYM` from dsymutil),
# has no dynamic symbol table for `nm -D` to read and no GNU binutils dumper,
# and Apple's arm64 PCS departs from AAPCS64 (variadic arguments on the stack,
# empty records dropped in C++). None of that is built. Windows on ARM and
# every other Linux architecture have no classifier.
#
# The gate stays because the alternative is four confusing failures deep in the
# pipeline instead of one clear message at load.
#
# Built is not the same as supported. Since 2026-12-19 Linux x86-64 is the one
# host every change is run on. Windows x86-64 and Linux AArch64 are paused:
# their code is all here and they load, but nothing runs there (no CI cell, no
# release check), so loading says so once. `host_support` is the one verdict;
# `__init__`, the docs' platform table and CI's host list follow it
# (test/test_host_support.jl holds CI's list equal to the supported hosts).

"The date of the last full run of every suite on a Windows machine."
const WINDOWS_LAST_RUN = "2026-11-30"
"The last day CI ran on a Linux AArch64 machine."
const AARCH64_LAST_RUN = "2026-12-11"

"""
    host_support(kernel = Sys.KERNEL, arch = Sys.ARCH) -> (status, message)

Whether RepliBuild runs on a host, and what to tell a person loading it there.

- `:supported`: every change is tested on this host. `message` is empty.
  Linux x86-64.
- `:paused`: the host's code is in the package and loads, but it is not tested
  at present and new work is not checked there. `__init__` warns with
  `message`. Windows x86-64 and Linux AArch64.
- `:unsupported`: something the pipeline needs is not built for this host.
  `__init__` raises `message`. macOS, and every other host.

The host is an argument so that a test asks about every host from one
(`test/test_host_support.jl`).
"""
function host_support(kernel::Symbol = Sys.KERNEL, arch::Symbol = Sys.ARCH)
    Sys.islinux(kernel) && arch === :x86_64 && return (:supported, "")
    paused(host, last_run) = (:paused,
        "RepliBuild is not tested on $host at present. It still loads here, but its tests " *
        "last ran on $host on $last_run and work since then is checked on Linux x86-64 " *
        "only, so a build or a call may fail. See " *
        "https://obsidianjulua.github.io/RepliBuild.jl/stable/support/")
    Sys.iswindows(kernel) && arch === :x86_64 && return paused("Windows", WINDOWS_LAST_RUN)
    Sys.islinux(kernel) && arch === :aarch64 && return paused("Linux AArch64", AARCH64_LAST_RUN)
    why = Sys.isapple(kernel) ?
        "macOS is unsupported: its Mach-O plumbing (DWARF in a .dSYM, no dynamic symbol " *
        "table, no GNU binutils dumper) and Apple's arm64 PCS are not built." :
        "No ABI classifier is built for $kernel on $arch (x86-64 SysV, " *
        "Microsoft x64 and AAPCS64 are)."
    return (:unsupported,
        "RepliBuild runs on Linux x86-64 (Windows x86-64 and Linux AArch64 load, untested); " *
        "detected $kernel on $arch. " * why)
end

# What loading does with a verdict. A paused host is told once per session: not
# again in each precompile worker that loads the package on the way to
# compiling something else (`generating_output`).
function _host_gate(status::Symbol, message::AbstractString;
                    generating_output::Bool = ccall(:jl_generating_output, Cint, ()) != 0)
    status === :unsupported && error(message)
    status === :paused && !generating_output && @warn message
    return nothing
end

__init__() = _host_gate(host_support()...)

"""
    _read_json(path)

Read a JSON file into `Dict{String,Any}` / `Vector{Any}`. Every JSON read in
`src/` goes through here; `test/test_json_mmap_hygiene.jl` fails on any other
read entry point.

It is one function rather than a keyword at each call site because the two JSON
majors need opposite things:

- JSON 0.21's `parsefile` memory-maps by default, and Julia releases a mapping
  only when the GC finalizes it. POSIX unlinks a mapped file; Windows refuses,
  so `clean()` failed on a build tree RepliBuild had just written, leaving
  `compilation_metadata.json` behind. `read(path, String)` opens, reads and
  closes, on both majors.
- JSON 1.x rejects `parsefile(…; use_mmap=false)` — `MethodError` in
  `JSON.LazyOptions` — and its default object is `JSON.Object`, not `Dict`.
  `dicttype=Dict{String,Any}` gives the same types under 0.21 and 1.x, nested
  objects included.

The two majors also disagree on an integer above `typemax(Int64)`: 1.x returns a
`BigInt`, 0.21 an `Int64` that wrapped modulo 2^64, silently. Every other
integer in the metadata (sizes, offsets, positions) is an `Int` under both, and
widening the read (`inttype`) would change that type for every consumer on one
major only. So the read stays as it is and a value that can exceed `Int64` is
repaired by its reader, where its width and signedness are known: enumerators
through `Wrapper._enumerator_value` (`test/test_enumerator_values.jl`).

Defined at package level because Builder, IRGen, Wrapper and ThunkBuilder all
read metadata.
"""
_read_json(path::AbstractString) = JSON.parse(read(path, String); dicttype=Dict{String,Any})

"""
    _parse_json(text)

`_read_json` for JSON that is not a file: what a tool printed (cargo's
`metadata`, and its build messages, one object per line). The same types on
both JSON majors, for the reason `_read_json` gives. The hygiene test counts
this and `_read_json` as the only two places `src/` parses JSON.
"""
_parse_json(text::AbstractString) = JSON.parse(String(text); dicttype=Dict{String,Any})

"""
    _metadata_int(x, default = nothing)

The integer a metadata value states, or `default` when it states none.

The metadata holds a number three ways: a record's `byte_size` is the text
the DWARF dump printed (`"0x18"`, or decimal), a member's `size` and `offset`
are JSON integers, and a size nothing recorded is `nothing`. Every reader of
one asks here, so that what counts as a number is decided once. What it
cannot read (`nothing`, a `Bool`, empty text, text that is no integer) is
`default`: the caller says what "no size" means where it is (`0` for a size
that is then checked, `-1`, or `nothing`).

Defined at package level because Builder, IRGen and Wrapper all read sizes.
"""
function _metadata_int(x, default = nothing)
    (x === nothing || x isa Bool) && return default
    try
        x isa Integer && return Int(x)
        s = x isa AbstractString ? x : string(x)
        return (startswith(s, "0x") || startswith(s, "0X")) ? parse(Int, s[3:end], base = 16) : parse(Int, s)
    catch
        return default
    end
end

# ============================================================================
# LOAD MODULES
# ============================================================================

# The flags a wrapped library is opened with, by the wrapper, by RepliBuild at
# run time and by the build's check.
include("Runtime/LibraryOpen.jl")
# The type every generated wrapper's C enums are (`OpenEnum`); wrappers name it.
include("Runtime/OpenEnums.jl")
# What a wrapper's type is when it is only a name: no way to make one in Julia.
include("Runtime/NoLayout.jl")
# The text in a `char name[N]` member (`RepliBuild.text`).
include("Runtime/CharArrays.jl")
# Storage and address checks for a record C aligns above 16 bytes, which no
# storage Julia makes is (`@over_aligned`); wrappers name it, and so does a
# Tier 2 call (`JITManager.pointer_arg`).
include("Runtime/AlignedRecords.jl")

# Which C++ class a Julia object is, and whether it may go where C++ takes
# another; wrappers list their classes with it.
include("Runtime/CxxClasses.jl")
# A `std::string` returned by value, read into a `String`; wrappers name it.
include("Runtime/StdStrings.jl")

# Builder: config, environment, compilation, metadata extraction
include("Builder.jl")

# IRGen: MLIR bindings, IR generation, JIT execution
include("IRGen.jl")

# What the compiler says about the C++ types a library returns or takes by
# value (must one be ended, can it be copied): a step of the build, loaded
# here because which types those are is IRGen's answer.
include("Builder/OwnershipUnit.jl")
# How a function the recipe says waits is called (`[wrap] blocking`).
include("Runtime/BlockingCalls.jl")
# What a function returned with its length in a parameter (`[wrap.lengths]`), copied.
include("Runtime/ReturnedLengths.jl")
# A C++ object Julia holds where C++ built it, ended by the destructor the
# build compiled for its type; wrappers name it.
include("Runtime/CxxObjects.jl")
# The C++ object behind an exception a wrapped call threw, as a class of the
# library; wrappers name it.
include("Runtime/CxxExceptions.jl")
# A Julia function where C++ takes a `std::function`, and a `std::function`
# called from Julia; wrappers name it.
include("Runtime/CxxFunctions.jl")
# A C++ class's virtual functions implemented in Julia: the build's subclass of
# each class (a step of the build, here because it writes `OwnershipUnit`'s
# preamble), and the object a wrapper makes of one.
include("Builder/OverrideUnit.jl")
include("Runtime/CxxOverrides.jl")
# A Julia vector where C++ takes or returns an array (a `std::vector`), copied
# each way by the functions the build compiled for the type; wrappers name it.
include("Runtime/CxxArrays.jl")
# A Julia `Pair` or `Tuple` where C++ takes a `std::pair` or a `std::tuple` of plain
# data, element by element where the build's compiler said each is; wrappers name it.
include("Runtime/CxxTuples.jl")
# A Julia vector's own memory behind a C++ view of elements (`std::span`);
# wrappers name it.
include("Runtime/CxxViews.jl")

# Text that is no `std::string` (wide strings, paths), and vectors of views of characters
include("Runtime/CxxTexts.jl")
# A Julia `IO` where C++ takes a `std::ostream&` or a `std::istream&`, through
# a string stream the build's functions make and end; wrappers name it.
include("Runtime/CxxStreams.jl")
# A Julia `Dict`, `Set`, `Vector` or value where C++ takes or returns any other
# container, read and built by the functions the build compiled for the type;
# wrappers name it.
include("Runtime/CxxContainers.jl")
# How a member of a live C++ object is read and written, by those functions;
# wrappers name it.
include("Runtime/CxxMembers.jl")
# The elements of a C++ container read where they are, and a container that lasts;
# wrappers name it.
include("Runtime/CxxElements.jl")

# What a generated Rust wrapper calls at run time (thunks, the catching frame).
include("Runtime/RustRuntime.jl")

# The headers read through Clang.jl (enums, callback typedefs): a module of its
# own that only the generators call, loaded before them.
include("Wrapper/ClangJLBridge.jl")

# Wrapper: Julia binding generation
include("Wrapper.jl")

# The Rust front end's generator: its own file and its own rules (it reads
# another metadata shape than the C and C++ generators).
include("Wrapper/Rust/GeneratorRust.jl")
include("Wrapper/Cpp/STLWrappers.jl")

# ThunkBuilder: bridge between Builder and IRGen (needs Wrapper.is_c_lto_safe)
include("IRGen/ThunkBuilder.jl")

# Debug: static inspection of what the JIT emitted. It reads artifacts off disk,
# so it loads last and can be used against a package this process never built.
# Its one upward reference is `Compiler._gnu_objdump` — a tool-discovery answer,
# not build state — which keeps that property: see Debug's `_objdump`, and the
# llvm-objdump trap it exists to avoid.
include("Debug/Debug.jl")

# Import submodules for internal use
using .LLVMEnvironment
using .ConfigurationManager
using .BuildBridge
using .DependencyResolver
using .ASTWalker
using .Discovery
using .ClangJLBridge
using .Compiler
using .DWARFParser
using .MLIRNative
using .JLCSIRGenerator
using .JITManager
# `RepliBuild.move(x)`, `RepliBuild.release!(x)`: what a caller does with a C++
# object a wrapper returned (not exported: the names are common words).
using .CxxObjects: Owned, move, release!, isalive, member, memberptr, setmember!, pointee
using .CxxExceptions: exception_object
# `RepliBuild.text(x.name)`: the text in a `char name[N]` member.
using .CharArrays: text
using .CxxElements: elements
# `RepliBuild.disown!(x)`: C++ deletes the object from here on, not Julia;
# `RepliBuild.shared(x)`: a `std::shared_ptr` owns it.
using .CxxOverrides: disown!, shared
using .Wrapper
using .STLWrappers
using .ThunkBuilder
using .EnvironmentDoctor
using .PackageRegistry
# NOT `using .Debug` — nothing in core calls it, and it exports generic names
# (`walk`, `disassemble`, `thunks`, `dwarf`) that would sit in this namespace
# waiting to collide with a future addition. Reached as `RepliBuild.Debug.x`.

# ============================================================================
# EXPORTS
# ============================================================================

# --- Core Build Orchestration ---
export build, wrap, info, discover, clean, ingest

# --- Environment & Registry ---
export check_environment
export use, register, unregister, list_registry, search, scaffold_package

# --- Submodules (direct access) ---
export Compiler, Wrapper, Discovery, ConfigurationManager, DWARFParser,
       JLCSIRGenerator, MLIRNative, STLWrappers,
       LLVMEnvironment, BuildBridge, ASTWalker, JITManager, ClangJLBridge,
       DependencyResolver, EnvironmentDoctor, PackageRegistry, Debug

# --- Everything else is INTERNAL and reachable qualified ---
#
# The public API is the three blocks above: the six pipeline verbs, the registry,
# and the submodules. Everything under those submodules stays reachable as
# `RepliBuild.Compiler.compile_to_ir`, `RepliBuild.parse_vtables`, and so on --
# removing an `export` does not remove a binding, it only stops `using RepliBuild`
# from dumping the name into the caller's namespace.
#
# This block used to publish 221 names, ~195 of them implementation detail:
# every DWARF parser entry point, the whole MLIR lifecycle, the IR-gen thunk
# emitters, BuildBridge's command runners, the config accessors. A generated
# wrapper is a namespace the LIBRARY populates, and the same logic applies one
# level up -- `execute`, `capture`, `lookup`, `search`, `info`, `build` are
# plausible names in a consumer's own code, and exporting them means
# `using RepliBuild` silently competes for them.
#
# If something here turns out to be genuinely public, export it deliberately and
# document it. The default is qualified access.

"""
    check_environment(; verbose=true, throw_on_error=false) -> ToolchainStatus

Run environment diagnostics to verify LLVM 22+, MLIR, CMake, and other toolchain requirements.

Prints a colorful report showing which tools are found, their versions, and installation
instructions for anything missing. Use `throw_on_error=true` to abort on missing requirements.

# Example
```julia
status = RepliBuild.check_environment()
status.ready          # true if Tier 3 (ccall) builds will work
status.tier2_ready    # true if MLIR JIT tier is also available
```
"""
function check_environment(; verbose::Bool=true, throw_on_error::Bool=false)
    return EnvironmentDoctor.check_environment(verbose=verbose, throw_on_error=throw_on_error)
end

"""
    scaffold_package(name::String; path::String=".") -> String

Generate a standardized Julia package for distributing RepliBuild wrappers.

Creates a complete package with Project.toml, replibuild.toml, source stub,
deps/build.jl hook, and test skeleton. Edit the replibuild.toml to point at
your C/C++ source, then `Pkg.build()` compiles and wraps automatically.

# Example
```julia
RepliBuild.scaffold_package("MyEigenWrapper")
```
"""
function scaffold_package(name::String; path::String=".", from_registry::Bool=true)
    return PackageRegistry.scaffold_package(name; path=path, from_registry=from_registry)
end

"""
    use(name::String; force_rebuild=false, verbose=true) -> Module

Load a wrapper by **local registry** name. Resolves dependencies, checks
environment, builds if needed, and returns the loaded Julia module.

The name must already be registered (`register(toml)`, or
`discover(path; build=true, wrap=true)`). There is no Hub fallback — a missing
name errors.

`use` loads the build `register` vendored while the project's inputs still match
it. After an edit it builds and wraps the project where it lives, vendors the
new build, and loads that; a project that has moved still loads from its last
vendored build. `force_rebuild=true` builds the project from nothing first (git
dependencies are fetched again).

Call it at top level: the module is defined while your code runs, so calling
into it from the function that called `use` needs `Base.invokelatest`.

# Example
```julia
RepliBuild.register("path/to/replibuild.toml")   # builds in place, vendors, adds to the Julia env
M = RepliBuild.use("myproject")                  # [project].name
```
"""
function use(name::String; force_rebuild::Bool=false, verbose::Bool=true)
    return PackageRegistry.use(name; force_rebuild=force_rebuild, verbose=verbose)
end

"""
    register(toml_path::String; name="", build=true, env=:default) -> RegistryEntry

Record a project in the global registry and vendor its build, so it loads in any
session by `RepliBuild.use(name)` and by `using <Module>`.

The project builds where it lives: `register` runs `build` and `wrap` on it (a
cache hit when its build is current), copies the result to
`~/.replibuild/builds/<hash>/`, writes a Julia package around it in
`~/.replibuild/packages/<Module>/`, and adds that package to the Julia
environment `env`:

- `:default` — the `@v#.#` environment, which every session can load from;
- `:active` — the active environment;
- a path to an environment;
- `nothing` — no environment; `use` still loads it.

`ENV["REPLIBUILD_JULIA_ENV"]` (`default`, `active`, `none`, or a path) changes
the default. A package's own Project.toml is never changed. `build=false`
records the project only, and `use(name)` builds it later. Name is inferred from
`[project].name` if not provided. `discover(path; build=true, wrap=true)` ends
by calling this.
"""
function register(toml_path::String; name::String="", verified::Bool=false,
                  build::Bool=true, env=PackageRegistry._default_julia_env())
    return PackageRegistry.register(toml_path; name=name, verified=verified, build=build, env=env)
end

"""
    unregister(name::String)

Remove a package from the global registry.
"""
function unregister(name::String)
    PackageRegistry.unregister(name)
end

"""
    list_registry()

Print all registered packages in the global RepliBuild registry.
"""
function list_registry()
    PackageRegistry.list_registry()
end

"""
    search(query::String="")

Browse the RepliBuild Hub catalog by name, description, tags, or language.
Does not register or install anything — `use` only sees the local registry.

```julia
RepliBuild.search()           # list catalog names
RepliBuild.search("json")     # filter by keyword
```
"""
function search(query::String="")
    PackageRegistry.search(query)
end

# ============================================================================
# PUBLIC API - Build Orchestration
# ============================================================================

"""
    discover(target_dir="."; force=false, build=false, wrap=false) -> String

Scan a C or C++ project and generate its replibuild.toml. In a directory that
holds a `Cargo.toml` and no replibuild.toml yet, the project is that Rust
crate: cargo is asked what it is, and the file names it under `[rust]`.

**This is the entry point for new projects.** Run this first to set up RepliBuild.

An existing replibuild.toml is kept, not rescanned, unless `force=true`; `build`
and `wrap` still run against it. With `build=true, wrap=true` it builds and
wraps the project where it lives, then registers it (`register`): the build is
vendored system-wide and added to the Julia environment.

# Arguments
- `target_dir`: Project directory to scan (default: current directory)
- `force`: Force rediscovery even if replibuild.toml exists (default: false)
- `build`: Automatically run build() after discovery (default: false)
- `wrap`: Automatically run wrap() after build (requires build=true, default: false)

# Returns
Path to the `replibuild.toml` file

# Workflow

## Basic workflow (step-by-step):
```julia
# 1. Discover and create config
toml_path = RepliBuild.discover()

# 2. Build the library
RepliBuild.build(toml_path)

# 3. Generate Julia wrappers
RepliBuild.wrap(toml_path)
```

## Chained workflow (automated):
```julia
# Discover → Build → Wrap (all at once)
toml_path = RepliBuild.discover(build=true, wrap=true)

# Or just discover and build
toml_path = RepliBuild.discover(build=true)
```

# Examples
```julia
# Discover current directory
RepliBuild.discover()

# Discover another directory
RepliBuild.discover("path/to/cpp/project")

# Force regenerate config
RepliBuild.discover(force=true)

# Full automated pipeline
RepliBuild.discover(build=true, wrap=true)
```
"""
function discover(path::String="."; force::Bool=false, build::Bool=false, wrap::Bool=false)
    result = Discovery.discover(path, force=force, build=build, wrap=wrap)
    return result
end


"""
    ingest(library_path; headers=String[], extra_link_libs=String[],
                         name="", project_dir=".", language=:c, build=false, wrap=false,
                         register=true) -> String

**EXPERIMENTAL.** Scaffold a `replibuild.toml` for **ingest mode**: wrap a pre-built
`.so` (built by upstream's own build system) without recompiling. RepliBuild only runs
DWARF metadata extraction + wrapper generation; the library must be built with `-g`.

Support matrix — the maintained, flagship path is the **source-build pipeline**
(`discover`/`build`/`wrap`), where RepliBuild's own version-matched compilation
guarantees the DWARF it consumes:

- `language = :c` — works for plain-C ABIs (Tier-3 `ccall` only, no bitcode/thunks),
  but is best-effort: upstream's compiler and debug-info settings are outside
  RepliBuild's control, so extraction quality varies. Prefer the source build when
  the sources compile under one flag set.
- `language = :cpp` — **NOT supported.** The C++ ABI surface (classes, methods,
  templates, virtual dispatch) requires the MLIR dialect to marshal calls and
  generate thunks, which only the source-build pipeline produces. Ingesting a C++
  library can at best expose its `extern "C"` surface; the generated wrapper for
  the C++ API proper is unusable. If the library ships a C API variant, ingest
  that with `language = :c` instead.

This is the fallback for C libraries with elaborate build systems (autotools, CMake
with code generators, configure scripts) that RepliBuild's source-build pipeline can't
reproduce.

# Arguments
- `library_path`: path to the pre-built `.so` / `.dylib` / `.dll`
- `headers`: header search dirs for type extraction (recommended)
- `extra_link_libs`: additional `-l` libraries the wrapper needs at load time
- `name`: project name (default: derived from library basename)
- `project_dir`: where to write replibuild.toml (default: cwd)
- `language`: `:c` or `:cpp` — drives wrapper generator selection
- `build`: also run `build()` after scaffolding
- `wrap`: also run `wrap()` (requires `build=true`)
- `register`: with `build=true, wrap=true`, register the project afterwards
  (`register`), as `discover` does; `false` builds and wraps only

Registration follows `discover`: a bare call writes the TOML and does nothing
else. With `build=true, wrap=true` it builds and wraps the project in
`project_dir`, then registers it, which vendors the build to
`~/.replibuild/builds/` and adds a package to a Julia environment (`@v#.#`
unless `ENV["REPLIBUILD_JULIA_ENV"]` names another). A registration failure
is thrown, not logged.

# Returns
Path to the generated `replibuild.toml`.

# Example
```julia
toml = RepliBuild.ingest("/usr/lib/libsqlite3.so",
                         headers=["/usr/include"],
                         name="sqlite_ingest",
                         build=true, wrap=true)
```
"""
function ingest(library_path::String;
                headers::Vector{String}=String[],
                extra_link_libs::Vector{String}=String[],
                name::String="",
                project_dir::String=".",
                language::Symbol=:c,
                build::Bool=false,
                wrap::Bool=false,
                register::Bool=true)

    language in (:c, :cpp) ||
        error("ingest: language must be :c or :cpp, got :$(language)")

    # Ingest is experimental and C-focused; the C++ ABI surface needs the
    # source-build pipeline (dialect marshalling + thunks). Warn loudly here
    # AND in ingest_library (hand-written [ingest] TOMLs bypass this function).
    if language == :cpp
        @warn """
        ingest(language=:cpp): the C++ API surface of an ingested binary is NOT supported.
        Classes, methods, templates, and virtual dispatch need the MLIR dialect thunks that
        only the source-build pipeline (discover/build/wrap) generates. At best the library's
        extern \"C\" surface will be usable; wrappers for the C++ API proper will not be.
        If the library ships a C API variant, ingest that with language=:c instead — or build
        from source. (See the Ingest section of the docs; tracking: issue #4.)"""
    else
        @info "ingest is experimental: best-effort C wrapping of a binary RepliBuild didn't build (Tier-3 ccall only). The maintained path is the source-build pipeline (discover/build/wrap)."
    end

    isfile(library_path) || error("Library not found: $library_path")
    library_abs = abspath(library_path)

    project_dir = abspath(project_dir)
    mkpath(project_dir)

    # Derive a project name from the library if the user didn't pick one.
    if isempty(name)
        base = basename(library_abs)
        # Strip lib prefix and shared-object suffixes.
        base = replace(base, r"\.so(\.\d+)*$" => "", r"\.dylib$" => "", r"\.dll$" => "")
        base = startswith(base, "lib") ? base[4:end] : base
        # Sanitize for use as a project/module name.
        name = isempty(base) ? "ingested_lib" : replace(base, r"[^A-Za-z0-9_]" => "_")
    end

    # Auto-derive a CamelCase module name (mirrors get_module_name's logic).
    parts = split(replace(name, r"[^A-Za-z0-9]" => "_"), "_")
    module_name = join([uppercasefirst(p) for p in parts if !isempty(p)], "")
    isempty(module_name) && (module_name = "IngestedLib")

    toml_path = joinpath(project_dir, "replibuild.toml")

    # Serialize through the stdlib printer, one section at a time so the emitted
    # order stays project → ingest → wrap (a bare `TOML.print` of one dict would
    # order by hash, and this file is meant to be read and hand-edited).
    #
    # This was hand-rolled interpolation — `println(io, "library = \"$library_abs\"")`
    # and friends — which is a SECOND, disagreeing derivation of what
    # `save_config` already does correctly, and it emitted invalid TOML for any
    # path containing a backslash. On Windows that is every absolute path:
    # `C:\Users\...` reaches the parser as the escape `\U`, which fails as
    # "invalid unicode scalar" rather than as anything mentioning quoting. The
    # library path, the header paths and the project name are all user-supplied
    # strings, so none of them can be assumed escape-free on any platform.
    open(toml_path, "w") do io
        println(io, "# Generated by RepliBuild.ingest — BYOB mode")
        TOML.print(io, Dict("project" => Dict("name" => name)))
        println(io)
        TOML.print(io, Dict("ingest" => Dict(
            "library"         => library_abs,
            "headers"         => collect(String, headers),
            "extra_link_libs" => collect(String, extra_link_libs),
        )))
        println(io)
        TOML.print(io, Dict("wrap" => Dict(
            "language"    => string(language),
            "module_name" => module_name,
        )))
    end

    # discover's rule (`Discovery._build_and_wrap`): only `build=true, wrap=true`
    # registers, and `register` itself builds and wraps in place before it
    # vendors. A bare ingest writes the TOML and nothing else. A failure
    # propagates: `register` adds a package to a Julia environment.
    build || return toml_path
    if wrap && register
        PackageRegistry.register(toml_path)
    else
        getfield(@__MODULE__, :build)(toml_path)
        wrap && getfield(@__MODULE__, :wrap)(toml_path)
    end

    return toml_path
end


"""
    build(toml_path="replibuild.toml"; clean=false)

Compile C++ project → library (.so/.dylib/.dll)

**What it does:**
1. Compiles your C++ code to LLVM IR
2. Links and optimizes IR
3. Generates library file
4. Extracts metadata (DWARF + symbols) for wrapping

**What it does NOT do:**
- Does NOT generate Julia wrappers (use `wrap()` for that)

# Arguments
- `toml_path`: Path to replibuild.toml configuration file (default: "replibuild.toml")
- `clean`: build from nothing, keeping only the sources the project downloaded
  (default: false)

**A rebuild does not take the package away.** Where `julia/` already holds a
wrapper, it stays as it is, loadable, until `wrap()` has written the new one:
the build's library waits in `.replibuild_cache/julia.next/`, and `wrap()` moves
library, metadata and wrapper into `julia/` together. A build or a wrap that
fails leaves `julia/` untouched. (Not for `[graph]`, `[rust]` and `[ingest]`
projects, which write in place.)

# Returns
Library path (String): where the library is once `wrap()` has run. For a
`[graph]` project, the output directory that holds every library of the graph
(see `GraphMode`).

# Examples
```julia
# Build using replibuild.toml in current directory
RepliBuild.build()

# Build with specific config file
RepliBuild.build("path/to/replibuild.toml")

# Clean build
RepliBuild.build(clean=true)

# Then generate Julia wrappers:
RepliBuild.wrap("replibuild.toml")
```
"""
function build(toml_path::String="replibuild.toml"; clean::Bool=false)

    # Resolve absolute path to TOML file
    toml_path = abspath(toml_path)

    # Validate environment before attempting build. A Rust project is asked
    # about the Rust toolchain and the readers a wrapper needs, and nothing
    # about the C and C++ compilers, which it never starts.
    env_status = EnvironmentDoctor.check_environment(verbose=false)
    if ConfigurationManager.is_rust_toml(toml_path)
        EnvironmentDoctor.rust_ready(env_status) || error(EnvironmentDoctor.rust_problem(env_status))
    elseif !env_status.ready
        EnvironmentDoctor.check_environment(verbose=true, throw_on_error=true)
    end

    if !isfile(toml_path)
        error("Configuration file not found: $toml_path\n" *
              "Run RepliBuild.discover($(repr(dirname(toml_path)))) first, or pass the path of an existing replibuild.toml.")
    end

    project_dir = dirname(toml_path)
    original_dir = pwd()

    try
        cd(project_dir)

        # Load config
        config = ConfigurationManager.load_config(toml_path)
        OutputSets.recover!(config)
        # The wrapper in place stays until `wrap` replaces it (`OutputSets`).
        staged = OutputSets.stageable(config)

        if clean
            # A rebuild from cold, from the sources already downloaded: they have
            # not changed, and deleting them only makes the build fetch them again.
            clean_internal(project_dir; deps=false,
                           keep_output=staged ? OutputSets.output_dir(config) : "")
            _clean_graph(toml_path)
            config = ConfigurationManager.load_config(toml_path)
        end
        config = DependencyResolver.resolve_dependencies(config)

        # Ingest mode: skip the whole compile pipeline, run metadata extraction over a
        # pre-built .so. Tier 3 (ccall) only — no LTO bitcode, no AOT thunks.
        if config.ingest !== nothing
            return abspath(Compiler.ingest_library(config))
        end

        # Graph mode: a CMake project of several libraries, each built and
        # extracted on its own. Returns the output directory that holds them.
        if config.graph !== nothing
            return GraphMode.build_graph_project(config)
        end

        # Rust: cargo and rustc compile and link the crate; RepliBuild sets
        # their flags and reads the library, its DWARF and the IR back.
        if config.rust !== nothing
            return abspath(RustBuild.build_rust_project(config; generator = PackageRegistry._generator_fingerprint()))
        end

        # A build that already waits for its wrap is what an unchanged project has.
        final = OutputSets.output_dir(config)
        staged || OutputSets.discard!(config)
        staged && OutputSets.pending(config) && (config = OutputSets.at_next(config))

        # Compile the project (C++ → IR → library + metadata)
        library_path = try
            Compiler.compile_project(config; staged = staged,
                                     # What `clean` would have emptied holds the new set and nothing else.
                                     clean = clean && final == joinpath(project_dir, "julia"))
        catch
            staged && OutputSets.abandon!(config)
            rethrow()
        end

        if library_path === nothing
            staged && OutputSets.abandon!(config)
            error("Compilation produced no library. Check that source files exist and are listed in the config.")
        end

        if OutputSets.pending(config)
            println("  waiting: ", OutputSets.waiting_notice(final))
            library_path = OutputSets.published(library_path)
        end

        # No AOT thunks here. `[compile] aot_thunks` thunks are compiled by wrap,
        # as its last stage, from the thunk set its generator decides
        # (Wrapper.wrap_library); this build would have had to guess that set.

        return abspath(library_path)

    finally
        cd(original_dir)
    end
end

"""
    wrap(toml_path="replibuild.toml"; headers=String[])

Generate Julia wrapper from compiled library

**What it does:**
1. Loads metadata from build (DWARF + symbols)
2. Generates Julia module with ccall wrappers
3. Creates type definitions from C++ structs
4. With `[compile] aot_thunks = true` (C++), compiles the thunks the wrapper binds
   into `lib<name>_thunks.<ext>` beside the library
5. Saves to julia/ directory. Where it holds a wrapper already, the new library,
   metadata, thunks and wrapper replace the old ones together, when all of them
   are written; a wrap that fails leaves them as they were

**Requirements:**
- Must run `build()` first
- Metadata must exist in julia/compilation_metadata.json
- AOT thunks need the JLCS dialect library and clang++, as `build` does for C++

# Arguments
- `toml_path`: Path to replibuild.toml configuration file (default: "replibuild.toml")
- `headers`: C++ headers for advanced wrapping (optional)

# Returns
Path to generated Julia wrapper file. For a `[graph]` project, the graph module
`<output>/<Module>.jl`, which includes one wrapper per library in load order.

# Examples
```julia
# Generate wrapper using replibuild.toml in current directory
RepliBuild.wrap()

# Generate wrapper with specific config file
RepliBuild.wrap("path/to/replibuild.toml")

# With headers for better type info
RepliBuild.wrap("replibuild.toml", headers=["mylib.h"])
```
"""
function wrap(toml_path::String="replibuild.toml"; headers::Vector{String}=String[])

    # Resolve absolute path to TOML file
    toml_path = abspath(toml_path)

    if !isfile(toml_path)
        error("Configuration file not found: $toml_path\n" *
              "Run RepliBuild.discover($(repr(dirname(toml_path)))) first, or pass the path of an existing replibuild.toml.")
    end

    project_dir = dirname(toml_path)
    original_dir = pwd()

    try
        cd(project_dir)

        # Load config
        config = ConfigurationManager.load_config(toml_path)
        # Dependency resolution is a BUILD concern. wrap() compiles nothing of the
        # project's (its one compile is the AOT thunks library, from the build's
        # library and metadata). What `resolve_dependencies` contributes — dep sources, link dirs, link
        # libs, dep include dirs — is read on the wrap path by exactly one
        # consumer: `wrap_with_clang`'s `config.compile.include_dirs`
        # (Wrapper/Generator.jl:849), which returns at its own `isempty(headers)`
        # guard before reading it. So on the default `wrap("replibuild.toml")`
        # every merge was computed and then read by nothing, while the resolver
        # ran a `git rev-parse`, a pin verification that can FETCH, and a full
        # `walkdir` of the clone collecting every .c/.cpp into `extra_sources`.
        # Worse, an absent clone takes the `!isdir(dep_path)` branch and CLONES
        # FROM THE NETWORK — so wrapping a prebuilt `.so` on a fresh checkout
        # reached upstream to build a config the wrapper never looked at.
        # Keyed on `headers`, which is the actual data dependency.
        if !isempty(headers)
            config = DependencyResolver.resolve_dependencies(config)
        end

        # Graph mode: one wrapper per library, then the graph module that
        # includes them in load order. Returns the graph module's path.
        if config.graph !== nothing
            isempty(headers) || error("wrap: `headers` does not apply to a [graph] project; " *
                                      "each library's headers come from its own include path.")
            return GraphMode.wrap_graph_project(config)
        end

        # Rust: its own generator, from the metadata its build wrote.
        if config.rust !== nothing
            isempty(headers) || error("wrap: `headers` does not apply to a [rust] project; a crate has none.")
            return abspath(GeneratorRust.wrap_project(config))
        end

        # Where to write: the set the last build left waiting, or a new one with
        # a copy of the library in place, or (nothing to keep) in place.
        OutputSets.recover!(config)
        final = OutputSets.output_dir(config)
        lib_name = ConfigurationManager.get_library_name(config)
        waiting = OutputSets.pending(config)
        staged = waiting || (isfile(joinpath(final, lib_name)) && OutputSets.stageable(config))
        if staged
            staging = waiting ? OutputSets.at_next(config) : OutputSets.start!(config)
            OutputSets.seed_wrap!(config; all = !waiting)
            config = staging
        end

        # Find library
        output_dir = ConfigurationManager.get_output_path(config)
        library_path = joinpath(output_dir, lib_name)

        if !isfile(library_path)
            error("Library not found: $library_path\nRun RepliBuild.build($(repr(toml_path))) first.")
        end

        # Generate wrapper (it refuses when compilation_metadata.json is missing)
        wrapper_path = try
            Wrapper.wrap_library(
                config,
                library_path,
                headers=headers,
                generate_tests=false,
                generate_docs=true
            )
        catch
            staged && OutputSets.abandon!(config)     # a waiting build stays: the next wrap takes it
            rethrow()
        end
        staged && OutputSets.publish!(config)

        return OutputSets.published(abspath(wrapper_path))

    finally
        cd(original_dir)
    end
end

"""
    clean(toml_path="replibuild.toml"; deps=nothing)

Remove what a build wrote: `build/`, `julia/` and the caches. The package has
no wrapper until it is built and wrapped again; to rebuild one that is in use,
call `build(toml_path; clean=true)` and `wrap(toml_path)`, which keep the old
wrapper until the new one replaces it.

The sources a project downloaded (the git checkouts and unpacked archives
under `.replibuild_cache/deps/`) are kept unless you say otherwise. They have
not changed, and deleting them only makes the next build download them again.

# Arguments
- `toml_path`: Path to replibuild.toml configuration file (default: "replibuild.toml")
- `deps`: what to do with the downloaded sources.
  - not given: at an interactive prompt, `clean` asks whether to delete them
    too, and keeps them on anything but `y`. Anywhere else (a script, a test,
    a notebook) it keeps them and says how to delete them.
  - `deps=false`: keep them, without asking. The next build checks each one
    against the recipe's pin instead of fetching it.
  - `deps=true`: delete them, without asking.

# Examples
```julia
# Clean using replibuild.toml in current directory
RepliBuild.clean()

# Clean specific project
RepliBuild.clean("path/to/replibuild.toml")

# In a script: keep the downloaded sources, ask nothing
RepliBuild.clean("path/to/replibuild.toml"; deps=false)

# Delete the downloaded sources too
RepliBuild.clean("path/to/replibuild.toml"; deps=true)
```
"""
function clean(toml_path::String="replibuild.toml"; deps::Union{Bool,Nothing}=nothing)
    # Resolve absolute path to TOML file
    toml_path = abspath(toml_path)

    if !isfile(toml_path)
        error("Configuration file not found: $toml_path")
    end

    project_dir = dirname(toml_path)
    delete_sources = _clean_deletes_sources(deps, joinpath(project_dir, ".replibuild_cache", "deps"))
    clean_internal(project_dir; deps=delete_sources)
    # What a rebuild keeps beside an output directory that is not `julia/`.
    output = get(get(TOML.parsefile(toml_path), "paths", Dict()), "output", "julia")
    output == "julia" ||
        OutputSets.forget!(OutputSets.output_dir(ConfigurationManager.load_config(toml_path)))
    _clean_graph(toml_path)
end

"A person can be asked: an interactive session whose input and output are a terminal."
_clean_can_ask(input::IO, output::IO) = isinteractive() && input isa Base.TTY && output isa Base.TTY

"""
    _clean_deletes_sources(deps, deps_dir; input, output, can_ask) -> Bool

Whether `clean` deletes the downloaded sources in `deps_dir`.

`deps` given is the answer. Not given: with nothing downloaded there is nothing
to keep (the whole cache goes, as it always did); otherwise a person is asked
when one can answer, and the sources are kept on anything but `y` or `yes`,
on an empty line and at end of input. Where nobody can be asked they are kept,
with a line saying how to delete them: a script that calls `clean(toml)` must
neither block on a question nor download the same sources again.
"""
function _clean_deletes_sources(deps::Union{Bool,Nothing}, deps_dir::AbstractString;
                                input::IO=stdin, output::IO=stdout,
                                can_ask::Bool=_clean_can_ask(input, output))::Bool
    deps === nothing || return deps
    (isdir(deps_dir) && !isempty(readdir(deps_dir))) || return true
    if !can_ask
        println(output, "  clean: downloaded sources kept in $deps_dir (`clean(toml; deps=true)` deletes them)")
        return false
    end
    sources = String[e for e in readdir(deps_dir) if isdir(joinpath(deps_dir, e))]
    bytes = 0
    for (root, _, files) in walkdir(deps_dir), f in files
        p = joinpath(root, f)
        islink(p) || (bytes += filesize(p))
    end
    println(output, "  clean: this project has downloaded sources: ", join(sources, ", "),
            " (", Base.format_bytes(bytes), ") in ", deps_dir)
    print(output, "  Delete them too? The next build would download them again. [y/N] ")
    flush(output)
    answer = lowercase(strip(readline(input)))
    yes = answer in ("y", "yes")
    yes || println(output, "  clean: downloaded sources kept")
    return yes
end

"""
    _clean_graph(toml_path)

For a `[graph]` project, delete its cmake build tree and its output directory
(libraries, wrappers, graph module). They live under `[paths] build` and
`output`, which need not be the default directories `clean_internal` knows.
Never a directory that holds the TOML or the CMake project (`output = "."`).
"""
function _clean_graph(toml_path::String)
    haskey(TOML.parsefile(toml_path), "graph") || return
    config = ConfigurationManager.load_config(toml_path)
    gc = config.graph
    # A dependency's checkout is `clean_internal`'s (the deps cache, kept by
    # `deps = false`); `source_dir` still answers where it is, fetched or not.
    source = GraphMode.source_dir(config)
    holds(dir, p) = startswith(Compiler._canon_path(p) * "/", Compiler._canon_path(dir) * "/")
    for dir in (gc.cmake_dir, gc.out_dir)
        isdir(dir) || continue
        if holds(dir, toml_path) || holds(dir, source)
            @warn "clean: not deleting $dir: it holds the project itself"
            continue
        end
        _rm_tree(dir)
        println("  clean: $dir")
    end
end

"""
    _rm_tree(path; attempts=5)

`rm(path, recursive=true, force=true)`, but tolerant of Windows delete
semantics.

On POSIX, unlinking a file that something still has open succeeds — the name
goes immediately and the inode outlives it. Windows has no such move: while any
handle remains, the file cannot be removed, and a directory holding it reports
ENOTEMPTY. `force=true` does not help, because the failure is not about
permissions.

Handles linger here for reasons that have nothing to do with RepliBuild and
that no amount of care on our side prevents:

  * a real-time virus scanner opens every freshly written `.dll` to inspect it,
    and a build produces one immediately before `clean` wants it gone;
  * the search indexer and Explorer preview do the same;
  * a wrapper loaded earlier in the session still has the library mapped, and
    `dlclose` is not something a caller of `clean` can be asked to arrange.

All but the last are transient — a fraction of a second — so a short backoff
turns a spurious hard failure into a pause nobody notices. A handle that is
genuinely held (a loaded library) still fails, and still should: silently
leaving a stale build directory is worse than saying so.

The retry only exists on Windows; POSIX takes the direct path unchanged.
"""
function _rm_tree(path::String; attempts::Int = Sys.iswindows() ? 5 : 1)
    local last_err
    for attempt in 1:attempts
        try
            rm(path, recursive=true, force=true)
            return true
        catch e
            last_err = e
            attempt == attempts && break
            # Clear read-only bits, which a cloud-sync client (OneDrive Files
            # On-Demand marks build trees ReadOnly + reparse point) sets on
            # files it has dehydrated. Those fail with EACCES, not ENOTEMPTY.
            if Sys.iswindows()
                try
                    run(pipeline(`attrib -R $(joinpath(path, "*.*")) /S /D`,
                                 stdout=devnull, stderr=devnull))
                catch
                end
            end
            sleep(0.2 * attempt)   # 0.2s, 0.4s, 0.6s, 0.8s
        end
    end
    throw(last_err)
end

# Internal clean function. `keep_output` is an output directory a rebuild is
# about to replace: it stays, with the links to it that processes loading it use.
function clean_internal(path::String; deps::Bool=true, keep_output::String="")
    # .debug holds the generated MLIR the JIT'd thunks carry in their DWARF, so
    # gdb can show source when you break in one. Regenerated at the next JIT
    # init from the module text, so removing it costs nothing but a rebuild.
    dirs_to_remove = ["build", "julia", ".replibuild_cache", ".debug"]

    # `deps=false` keeps `.replibuild_cache/deps/`, the vendored git clones, and
    # removes the rest of the cache entry by entry: the IR cache, the project
    # hash and the slices. The next build re-checks each clone's pin marker
    # (DependencyResolver) instead of fetching it, which for a Boost-sized
    # dependency is the difference between seconds and minutes.
    keep_deps = !deps
    links = isempty(keep_output) ? "" : OutputSets.loading_dir(keep_output)
    removed = String[]
    for dir in dirs_to_remove
        dir_path = joinpath(path, dir)
        dir_path == keep_output && continue
        if isdir(dir_path)
            try
                if keep_deps && dir == ".replibuild_cache"
                    kept = false
                    for entry in readdir(dir_path)
                        if entry == "deps"
                            kept = true
                            continue
                        end
                        joinpath(dir_path, entry) == links && continue
                        _rm_tree(joinpath(dir_path, entry))
                    end
                    kept || isdir(links) || _rm_tree(dir_path)
                    push!(removed, kept ? ".replibuild_cache (deps/ kept)" : dir)
                    continue
                end
                _rm_tree(dir_path)
            catch e
                # Windows will not delete a file a running process has loaded,
                # and the raw IOError does not say which process that is.
                hint = Sys.iswindows() ?
                    "\nWindows cannot delete a library a running process has loaded — usually a " *
                    "Julia session that included the wrapper. Close it and run clean again." : ""
                error("Could not delete $dir_path: $(sprint(showerror, e))$hint")
            end
            push!(removed, dir)
        end
    end
    if !isempty(removed)
        println("  clean: $(join(removed, ", "))")
    end
end

"""
    info(toml_path="replibuild.toml")

Show project status (config, library, wrapper)

# Arguments
- `toml_path`: Path to replibuild.toml configuration file (default: "replibuild.toml")

# Examples
```julia
# Show info for current directory
RepliBuild.info()

# Show info for specific project
RepliBuild.info("path/to/replibuild.toml")
```
"""
function info(toml_path::String="replibuild.toml")
    toml_path = abspath(toml_path)

    if !isfile(toml_path)
        println("No replibuild.toml at: $toml_path")
        return
    end

    project_dir = dirname(toml_path)
    data = TOML.parsefile(toml_path)
    project = get(data, "project", Dict())

    println("RepliBuild | $(get(project, "name", "unnamed"))")

    if haskey(data, "graph")
        GraphMode.describe(stdout, ConfigurationManager.load_config(toml_path))
        return
    end

    julia_dir = joinpath(project_dir, "julia")
    if isdir(julia_dir)
        lib_files = filter(f -> endswith(f, ".so") || endswith(f, ".dylib") || endswith(f, ".dll"),
                          readdir(julia_dir))
        if !isempty(lib_files)
            println("  library: $(lib_files[1])")
        else
            println("  library: not built")
        end

        jl_files = filter(f -> endswith(f, ".jl"), readdir(julia_dir))
        if !isempty(jl_files)
            println("  wrapper: $(jl_files[1])")
        else
            println("  wrapper: not generated")
        end

        lto_bc_files = filter(f -> endswith(f, "_lto.bc") && !contains(f, "thunks"), readdir(julia_dir))
        if !isempty(lto_bc_files)
            println("  lto_ir:  $(lto_bc_files[1])")
        end

        aot_bc_files = filter(f -> endswith(f, "_thunks_lto.bc"), readdir(julia_dir))
        if !isempty(aot_bc_files)
            println("  aot_ir:  $(aot_bc_files[1])")
        end

        aot_lib_files = filter(f -> contains(f, "_thunks") && (endswith(f, ".so") || endswith(f, ".dylib") || endswith(f, ".dll")), readdir(julia_dir))
        if !isempty(aot_lib_files)
            println("  aot_lib: $(aot_lib_files[1])")
        end
    else
        println("  not built yet")
    end
    OutputSets._read_state(julia_dir).state === :built &&
        println("  waiting: ", OutputSets.waiting_notice(julia_dir))

end

# ============================================================================
# MODULE INITIALIZATION
# ============================================================================

# Last: it calls into the modules above.
include("PrecompileWorkload.jl")

end # module RepliBuild
