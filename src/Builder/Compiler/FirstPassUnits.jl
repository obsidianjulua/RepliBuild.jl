# Compiler/FirstPassUnits.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# Units generated before the first link: the templates unit
# (`[types] templates`), `[types] records`, `[types] instantiate`,
# `[compile] header_sources`. `generate_type_units` writes the three of
# `[types]`, for a single library and for a library of a graph.

"""
    _types_table(config) -> String

The TOML table `config.types` was written in, for messages: `[types]`, or for
a library of a graph its own `[graph.types.<target>]`, which names it.
"""
_types_table(config::RepliBuildConfig)::String =
    config.graph === nothing ? "[types]" : ConfigurationManager.graph_types_table(config.project.name)

"The keys that list the headers a `[types]` unit includes, for messages. A graph library has no `[wrap]` keys."
_type_header_keys(config::RepliBuildConfig)::String =
    config.graph === nothing ? "[wrap] shim_headers and [types] template_headers" :
                               _types_table(config) * " template_headers"

"""
    generate_type_units(config, cpp_files) -> cpp_files

`cpp_files` with the units `config.types` is compiled into, each only when its
list has entries: the templates unit, the records unit and the instantiate
unit. They are compiled in the first pass, so the first link and the first
extraction have what they define, and once they are,
`record_template_instance_symbols!` reads the templates unit's IR for the
link. `compile_project` and graph mode (`GraphBuild.type_units`) both call it.
"""
function generate_type_units(config::RepliBuildConfig, cpp_files::Vector{String})::Vector{String}
    cpp_files = generate_template_instantiations(config, cpp_files)
    # ...the unit that makes `[types] records` visible to the DWARF.
    cpp_files = generate_visible_records(config, cpp_files)
    # ...and the unit emitting the functions `[types] instantiate` names. It
    # writes its symbols beside it for every link of this build
    # (`create_library`).
    return generate_instantiated_functions(config, cpp_files)
end

"""
Auto-detect STL headers needed for template instantiations.
"""
function _auto_detect_stl_headers(templates::Vector{String})::Vector{String}
    headers = Set{String}()
    for t in templates
        if startswith(t, "std::vector")
            push!(headers, "<vector>")
        elseif startswith(t, "std::basic_string") || startswith(t, "std::string")
            push!(headers, "<string>")
        elseif startswith(t, "std::map")
            push!(headers, "<map>")
        elseif startswith(t, "std::unordered_map")
            push!(headers, "<unordered_map>")
        elseif startswith(t, "std::set")
            push!(headers, "<set>")
        elseif startswith(t, "std::unordered_set")
            push!(headers, "<unordered_set>")
        elseif startswith(t, "std::deque")
            push!(headers, "<deque>")
        elseif startswith(t, "std::list")
            push!(headers, "<list>")
        end
    end
    return collect(headers)
end

# =============================================================================
# FORCED ODR-USE OF CONTAINER MEMBERS
# -----------------------------------------------------------------------------
# `template class std::vector<int>;` is not enough to put std::vector<int>'s
# members in the binary, and on libc++ it puts almost none of them there.
#
# libc++ marks nearly every inline member `_LIBCPP_HIDE_FROM_ABI`, which expands
# to `__attribute__((exclude_from_explicit_instantiation))`. That attribute means
# exactly what it says: an explicit instantiation emits NOTHING for that member.
# It exists only where some translation unit actually odr-uses it. There is no
# knob to turn this off — libc++'s __config gates the attribute on
# `__has_attribute`, not on any user-settable macro.
#
# Measured on a real build before this: std::vector<int> carried ONE symbol, its
# destructor, and CppVector had no size() and no push_back() to bind. What did
# survive — size, push_back, operator[] — survived only because the fixture's own
# C++ happened to call them. std::map's at() and count(), which nothing called,
# were simply absent. libstdc++ emits every member on explicit instantiation, so
# none of this was visible on Linux.
#
# The generated functions below are never called. Their only job is to be
# compiled: naming a member odr-uses it, and the symbol lands in the binary.
#
# Every touch is guarded by `if constexpr` on whether the expression is valid for
# that container at all, so ONE generic body covers vector, string, map, set,
# deque and list with no per-container table — std::list has no operator[],
# std::vector no key_type, std::map no push_back, and each simply drops out.
# Arguments are spelled with the container's own nested typedefs for the same
# reason: value_type, key_type and size_type say what the container wants
# without this code having to know which container it is.
#
# `if constexpr` covers the immediate context only. A member whose body hard-
# errors deep inside its own instantiation would still break the TU, so the
# caller syntax-checks the generated file and falls back to the bare
# instantiations if it does not compile. Nothing that builds today can regress.
# =============================================================================

"The C++ preamble: a T& for any T, and the `if constexpr` guard the touches ride on."
const _TEMPLATE_FORCE_PREAMBLE = raw"""
// ── Forced odr-use (see generate_template_instantiations) ───────────────────
// None of this is ever called. It exists so that naming a member odr-uses it,
// which is what makes libc++ emit a member that `template class C;` skips.
#include <type_traits>

namespace replibuild_force {

// A T& for any T, including types that are not default-constructible. Never
// evaluated: every caller below sits in a function that is never called.
// Used for METHOD ARGUMENTS (value_type, key_type), not for constructing the
// container itself — that is `T c;` in the force body, which is also what
// puts a standalone default ctor in the .so (see _template_force_body).
template <class T> T& ref() { return *reinterpret_cast<T*>(1); }

// Runs `f(c)` only if that is a valid expression. The discarded branch of an
// `if constexpr` is not instantiated, so a member the container does not have
// costs nothing and errors nowhere.
template <class F, class C>
inline void touch(F&& f, C& c) {
    if constexpr (std::is_invocable_v<F&, C&>) { f(c); }
}

}  // namespace replibuild_force

// The container's own type, for naming its nested typedefs.
#define RB_SELF std::decay_t<decltype(x)>

// The lambda's trailing return type is what does the SFINAE: if EXPR is not
// valid for this container the lambda is not invocable, and `touch` drops it.
#define RB_TOUCH(EXPR)                                                         \
    ::replibuild_force::touch(                                                 \
        [](auto& x) -> decltype((EXPR), void()) { (void)(EXPR); }, c)
"""

# Every member name `_classify_stl_method` knows how to classify. Element access,
# lookup, insertion and erasure appear twice: once in the sequence spelling (an
# index) and once in the associative one (a key). A container has one or the
# other, never both, and the guard drops whichever it does not have.
const _TEMPLATE_FORCE_EXPRS = [
    # Observers
    "x.size()", "x.length()", "x.empty()", "x.capacity()", "x.max_size()",
    "x.data()", "x.c_str()", "x.begin()", "x.end()", "x.front()", "x.back()",
    # Mutators taking nothing
    "x.clear()", "x.pop_back()",
    # Sized operations
    "x.reserve(0)", "x.resize(0)",
    # Element access
    "x.at(::replibuild_force::ref<const typename RB_SELF::size_type>())",
    "x.at(::replibuild_force::ref<const typename RB_SELF::key_type>())",
    "x[::replibuild_force::ref<const typename RB_SELF::size_type>()]",
    "x[::replibuild_force::ref<const typename RB_SELF::key_type>()]",
    # Lookup
    "x.find(::replibuild_force::ref<const typename RB_SELF::key_type>())",
    "x.count(::replibuild_force::ref<const typename RB_SELF::key_type>())",
    # Insertion and erasure
    "x.push_back(::replibuild_force::ref<const typename RB_SELF::value_type>())",
    "x.insert(::replibuild_force::ref<const typename RB_SELF::value_type>())",
    "x.insert(x.begin(), ::replibuild_force::ref<const typename RB_SELF::value_type>())",
    "x.erase(x.begin())",
    "x.erase(::replibuild_force::ref<const typename RB_SELF::key_type>())",
    # std::string's own
    "x.append(::replibuild_force::ref<const RB_SELF>())",
]

"""
One never-called function per instantiated container, touching every member in
`_classify_stl_method`'s vocabulary.

Default-constructs `T c` rather than taking `T&`. `template class T;` does not
emit the header-inline default ctor as a standalone symbol, and the Julia
factory calls `T()` with no extra args — so a force body that never names
`T t;` leaves `create_std_map_*` memset-zeroing a live `std::map`.

`used` keeps the function through dead-code removal of an unreferenced static.
The anonymous namespace keeps it out of the DLL's export table. `-fno-inline`
on this generated TU (see `_template_tu_compile_flags`) is what stops the
ctor being inlined *into* this function at `-O2`; `noinline` on the function
alone is not enough — clang still inlines `vector()` into a noinline caller.
"""
function _template_force_body(instantiation_type::String, index::Int; exprs = _TEMPLATE_FORCE_EXPRS)::String
    io = IOBuffer()
    println(io, "namespace {")
    println(io, "#if defined(__GNUC__) || defined(__clang__)")
    println(io, "__attribute__((used))")
    println(io, "#endif")
    println(io, "void replibuild_force_$(index)() {")
    println(io, "    $instantiation_type c;")
    for expr in exprs
        println(io, "    RB_TOUCH($expr);")
    end
    println(io, "}")
    println(io, "}  // namespace")
    return String(take!(io))
end

"Generated instantiation TU (`replibuild_templates.cpp`), not a library source."
_is_template_instantiation_tu(cpp_file::AbstractString)::Bool =
    basename(cpp_file) == "replibuild_templates.cpp"

"""
Extra flags for the generated instantiation TU only.

`-fno-inline` is load-bearing at `-O2`: a `T c;` in the force body still
inlines `vector()` into that function unless inlining is off for the TU.
clang 22 ignores `-fkeep-inline-functions`. This is not a per-file flag on
library sources — it applies only to the file RepliBuild generated.
"""
function _template_tu_compile_flags(cpp_file::AbstractString)::Vector{String}
    _is_generated_force_tu(cpp_file) || return String[]
    # A specialization left to the forced unit has no constructor here, and
    # clang describes a class by default only where one is compiled.
    return _lists_member_instances(cpp_file) ? ["-fno-inline", "-Xclang", "-fno-use-ctor-homing"] : ["-fno-inline"]
end

"Does this templates unit leave a specialization to the forced unit, member by member (`_write_template_tu`)?"
_lists_member_instances(cpp_file::AbstractString)::Bool =
    _is_template_instantiation_tu(cpp_file) && isfile(cpp_file) &&
    any(startswith("template void replibuild_force::whole<"), eachline(IOBuffer(read(cpp_file))))

"""
Per-file compile fingerprint: the templates TU carries extra flags the others do
not. It is written to the IR's `.key` sidecar, so it is SHA-256 (`_key_feed!`):
under `Base.hash` a Julia switch recompiled the templates TU.
"""
function _file_compile_fingerprint(config_fp::String, cpp_file::AbstractString)::String
    isempty(config_fp) && return config_fp
    if _is_generated_force_tu(cpp_file)
        ctx = SHA.SHA256_CTX()
        _key_feed!(ctx, config_fp)
        _key_feed!(ctx, "template-tu-fno-inline-v1")
        _lists_member_instances(cpp_file) && _key_feed!(ctx, "no-ctor-homing")
        return bytes2hex(SHA.digest!(ctx))
    end
    return config_fp
end

"""
Write the instantiation TU. `force` adds the odr-use block; without it this is
the bare form. An entry of `by_member` has a member that does not compile for
its arguments, so it is not instantiated whole: the unit only uses the class
(`replibuild_force::whole<T>`), which describes it with every member it
declares, and the forced unit compiles those one by one. One of the standard
library's, whose members the forced unit never compiles, has the statements
`touches` gives for it (`_compiling_touches`) as its odr-use block.
"""
function _write_template_tu(path::String, headers::Vector{String},
                            instantiation_types::Vector{String}, force::Bool;
                            by_member = Set{String}(), touches::AbstractDict = Dict{String,Vector{String}}())
    open(path, "w") do io
        println(io, "// Auto-generated by RepliBuild to force template instantiations")
        for header in headers
            if startswith(header, "<") || startswith(header, "\\\"")
                println(io, "#include $header")
            else
                println(io, "#include \"$header\"")
            end
        end
        println(io, "")
        isempty(by_member) ||
            println(io, "namespace replibuild_force { template <class T> void whole(T*) { (void)sizeof(T); } }")
        for t in instantiation_types
            println(io, t in by_member ? "template void replibuild_force::whole<$t>($t*);" : "template class $t;")
        end
        # One tag per entry, so the symbol table says how the compiler spells
        # each listed type: `template void replibuild_force::tag<T, N>(T*);`
        # demangles with T in its canonical form (a typedef resolved, default
        # template arguments written out, `Clipper2Lib::Point64` →
        # `Clipper2Lib::Point<long>`), and `_stl_methods_from_nm` reads N and
        # T back to match entry N against nm's spelling of its members.
        println(io, "")
        println(io, "namespace replibuild_force { template <class T, int N> void tag(T*) {} }")
        for (i, t) in enumerate(instantiation_types)
            println(io, "template void replibuild_force::tag<$t, $(i - 1)>($t*);")
        end
        if force
            println(io, "")
            println(io, _TEMPLATE_FORCE_PREAMBLE)
            for (i, t) in enumerate(instantiation_types)
                println(io, "")
                print(io, _template_force_body(t, i))
            end
            println(io, "")
            println(io, "#undef RB_TOUCH")
            println(io, "#undef RB_SELF")
        elseif !isempty(touches)
            println(io, "")
            println(io, _TEMPLATE_FORCE_PREAMBLE)
            for (i, t) in enumerate(instantiation_types)
                haskey(touches, t) || continue
                println(io, "")
                print(io, _template_force_body(t, i; exprs = touches[t]))
            end
        end
    end
end

# =============================================================================
# A SPECIALIZATION WITH A MEMBER THAT DOES NOT COMPILE
# -----------------------------------------------------------------------------
# `template class T;` compiles every member of T, and C++ asks that of no
# program: a member is compiled where it is used, so a class template may have
# members that are valid only for some arguments. Eigen's `Matrix(x, y, z)`
# asserts a vector of three, Boost.Multiprecision's `%=` an integer type,
# simdjson's `simdjson_result<double>` has a conversion nothing converts by.
# One such member stopped the whole build, and the type could not be listed.
#
# Only when the bare unit does not compile, each entry is tried by itself: one
# whose class is fine and whose `template class` is not is left to the forced
# unit (`by_member`), which has a line per member, drops the ones the compiler
# refuses with its message, and keeps the rest. An entry whose class does not
# compile at all is written as it was, and its error stops the build.
# =============================================================================

"The sidecar naming the types the templates unit left to the forced unit, as the compiler names them (`_member_by_member_records!`)."
_template_members_path(config::RepliBuildConfig) = joinpath(get_cache_path(config), "replibuild_template_members.json")

"The include block of a generated unit's probe: each header as the templates unit includes it."
_template_include_text(headers) =
    join([startswith(h, "<") || startswith(h, "\\\"") ? "#include $h\n" : "#include \"$h\"\n" for h in headers])

"""
    _ill_formed_instances(config, headers, types) -> Set{String}

The `[types] templates` entries that are classes the compiler accepts and
whose explicit instantiation it refuses, each asked by itself.
"""
function _ill_formed_instances(config::RepliBuildConfig, headers, types)::Set{String}
    inc = _template_include_text(headers)
    verdict = fill(false, length(types))
    Threads.@threads for i in eachindex(types)
        path = joinpath(get_cache_path(config), "replibuild_templates_probe_$(i).cpp")
        t = types[i]
        (whole, _) = _unit_probe(config, path, inc * "template class $t;\n")
        if !whole
            (class, _) = _unit_probe(config, path, inc * "static_assert(sizeof($t) > 0, \"\");\n")
            verdict[i] = class
        end
        rm(path; force = true)
    end
    return Set{String}(types[i] for i in eachindex(types) if verdict[i])
end

"""
    _compiling_touches(config, headers, t) -> Union{Nothing,Vector{String}}

The statements of the odr-use block (`_TEMPLATE_FORCE_EXPRS`) that compile for
the standard container `t`: `if constexpr` leaves out a member `t` does not
have, not one whose body is an error (`push_back(const T&)` of a vector of
`std::unique_ptr`). `nothing` when no choice of them compiles.
"""
function _compiling_touches(config::RepliBuildConfig, headers, t::AbstractString)
    exprs = copy(_TEMPLATE_FORCE_EXPRS)
    path = joinpath(get_cache_path(config), "replibuild_templates_probe_touch.cpp")
    for _ in 1:4
        text = _template_include_text(headers) * _TEMPLATE_FORCE_PREAMBLE * "\n" * _template_force_body(String(t), 1; exprs = exprs)
        (ok, out) = _unit_probe(config, path, text)
        rm(path; force = true)
        ok && return exprs
        bad = _unit_bad_lines(out, path)
        lines = split(text, '\n')
        gone = Set{String}(m.captures[1] for (n, _) in bad if n <= length(lines)
                           for m in (match(r"^    RB_TOUCH\((.*)\);$", lines[n]),) if m !== nothing)
        isempty(gone) && return nothing
        filter!(e -> !(e in gone), exprs)
    end
    return nothing
end

"""
    _member_by_member_records!(config, struct_defs) -> Set{String}

The `struct_definitions` keys of the types the templates unit left to the
forced unit (`_ill_formed_instances`). Each is marked as declared for that
unit too (`decl_files`), so its rows include `[types] template_headers`: an
element type's header is among those, and the class template's own names none.
"""
function _member_by_member_records!(config::RepliBuildConfig, struct_defs::AbstractDict)::Set{String}
    out = Set{String}()
    path = _template_members_path(config)
    isfile(path) || return out
    for (_, spelled) in _read_json(path)
        _record_defined(struct_defs, spelled) || continue
        scoped = string(something(get(spelled, "scope", nothing), ""), "::", spelled["name"])
        key = haskey(struct_defs, scoped) ? scoped : String(spelled["name"])
        push!(out, key)
        unit = joinpath(get_cache_path(config), "replibuild_templates.cpp")
        files = String[String(f) for f in get(struct_defs[key], "decl_files", String[])]
        unit in files || (struct_defs[key]["decl_files"] = sort!(push!(files, unit)))
    end
    return out
end

"Say, by type, which members of a `[types] templates` entry do not compile for its arguments and are left out (`_ill_formed_instances`)."
function _report_dropped_members(config::RepliBuildConfig, metadata_path::AbstractString)
    (isempty(config.types.templates) || config.wrap.language != :cpp) && return String[]
    isfile(_template_members_path(config)) || return String[]
    meta = _read_json(metadata_path)
    keys_of = _member_by_member_records!(config, get(meta, "struct_definitions", Dict{String,Any}()))
    out = String[]
    for plan in ("inline_constructors", "inline_methods"), s in get(get(meta, plan, Dict{String,Any}()), "skipped", Any[])
        reason = String(get(s, "reason", ""))
        (String(get(s, "class", "")) in keys_of && startswith(reason, "does not compile")) || continue
        push!(out, "$(something(_demangle(String(s["symbol"])), s["symbol"])): $reason")
    end
    isempty(out) || println("  templates: $(length(out)) member(s) of $(_types_table(config)) templates instances are left out, each invalid ",
                            "for its class's arguments:\n", join(("    " * l for l in out), "\n"))
    return out
end

"""
Does the generated TU compile? Decides whether the odr-use block can stay.

An unavailable probe compiler counts as NOT compiling: the forcing block is the
optional half of this file, so anything that cannot be verified is dropped
rather than risked.
"""
function _template_tu_compiles(config::RepliBuildConfig, path::String)::Tuple{Bool,String}
    probe = _probe_compiler(:cpp)
    flags = get_compile_flags(config)
    incs  = include_args(config)
    defs  = ["-D$(k)=$(v)" for (k, v) in config.compile.defines]
    errbuf = IOBuffer()
    try
        p = run(pipeline(ignorestatus(`$probe -fsyntax-only $flags $incs $defs $path`),
                         stdout = devnull, stderr = errbuf))
        return (p.exitcode == 0, String(take!(errbuf)))
    catch e
        return (false, "probe compiler unavailable: $e")
    end
end

"""
Generate a dummy C++ file to explicitly instantiate requested templates
so they appear in the DWARF metadata.
"""
function generate_template_instantiations(config::RepliBuildConfig, cpp_files::Vector{String})::Vector{String}
    rm(_template_members_path(config); force = true)
    if isempty(config.types.templates)
        return cpp_files
    end

    cache_dir = get_cache_path(config)
    mkpath(cache_dir)
    dummy_file = joinpath(cache_dir, "replibuild_templates.cpp")

    # Merge user-specified headers with auto-detected STL headers
    auto_headers = _auto_detect_stl_headers(config.types.templates)
    all_headers = unique(vcat(config.types.template_headers, auto_headers))

    # STL typedefs that must be expanded to their underlying template class
    # for explicit instantiation to be valid C++.
    stl_typedef_expansions = Dict{String,String}(
        "std::string"  => "std::basic_string<char>",
        "std::wstring" => "std::basic_string<wchar_t>",
        "std::u16string" => "std::basic_string<char16_t>",
        "std::u32string" => "std::basic_string<char32_t>",
    )

    instantiation_types = [get(stl_typedef_expansions, t, t) for t in config.types.templates]

    # Written with the odr-use block, then verified. `template class C;` alone
    # leaves libc++ containers nearly empty (see the section comment above), so
    # the block is what makes the mechanism work there — but it is generated C++
    # over user-chosen element types, and a member that hard-errors inside its
    # own instantiation is outside what `if constexpr` can guard. So it is
    # checked before it is trusted, and dropped if it does not compile: a build
    # that works today cannot start failing because of this.
    _write_template_tu(dummy_file, all_headers, instantiation_types, true)
    (ok, output) = _template_tu_compiles(config, dummy_file)
    ill_formed = Set{String}()
    if !ok
        _write_template_tu(dummy_file, all_headers, instantiation_types, false)
        # Not even the bare form: a member that is an error for its class's
        # arguments, whose class is then compiled member by member.
        _template_tu_compiles(config, dummy_file)[1] ||
            (ill_formed = _ill_formed_instances(config, all_headers, instantiation_types))
    end
    if !isempty(ill_formed)
        listed = String[t for t in instantiation_types if t in ill_formed]
        touches = Dict{String,Vector{String}}()
        for t in listed
            startswith(t, r"(::)?std::") || continue
            exprs = _compiling_touches(config, all_headers, t)
            exprs === nothing || (touches[t] = exprs)
        end
        _write_template_tu(dummy_file, all_headers, instantiation_types, false; by_member = ill_formed, touches = touches)
        text = _template_include_text(all_headers) *
               "namespace replibuild_force { template <class T> void whole(T*) { (void)sizeof(T); } }\n"
        spelled = _record_spelling_probe(config, joinpath(cache_dir, "replibuild_templates_probe.cpp"), text, listed)
        rm(joinpath(cache_dir, "replibuild_templates_probe.cpp"); force = true)
        open(_template_members_path(config), "w") do io
            JSON.print(io, something(spelled, Dict{String,Any}()))
        end
        println("  templates: $(join(listed, ", ")): a member does not compile for these arguments, so the ",
                "members are compiled one at a time")
    elseif !ok
        @warn """
              $(config.graph === nothing ? "" : _types_table(config) * " templates: ")Template odr-use forcing did not compile — falling back to bare explicit \
              instantiations. On libstdc++ that is the same thing; on libc++ any container \
              member your own code never calls will be missing from the build, and binding \
              it will fail with "no <method> thunk available".
              """ templates=instantiation_types output=strip(output)
    end

    return vcat(cpp_files, [dummy_file])
end

# What the templates unit's `template class T;` lines define is the members of
# each listed specialization, and under `-fvisibility=hidden` every one of
# them is hidden: in the library as a local symbol, out of the dynamic table,
# and so out of the wrapper. A library class template's members were bound
# only one by one, through `[types] instantiate` (Imath's `Vec3<double>::length2`
# and the rest, 2026-12-12). The compiler says which definitions those are:
# an explicit instantiation definition is `weak_odr`, while what the unit only
# instantiates implicitly on the way (a function template a member calls, a
# standard-library internal) is `linkonce_odr`. The ones it also made hidden
# are written beside the unit and made exportable at link with the forced and
# instantiated sets (`create_library`). RepliBuild's own helpers
# (`replibuild_force::tag<T, N>`) stay as they are, and so does the standard
# library: a container's members are `_stl_exportable_ir`'s. A build with
# default visibility hides none, writes an empty set and links byte for byte
# as before.

"The sidecar naming the hidden definitions the templates unit's explicit instantiations make, read at link time (`_template_instance_symbols`)."
_template_symbols_path(config::RepliBuildConfig) = joinpath(get_cache_path(config), "replibuild_templates.json")

"""
    _hidden_explicit_instantiations(ir_path) -> Vector{String}

The functions (and their aliases: a constructor's `C1` is one) that an IR
file defines with `weak_odr` linkage and `hidden` visibility, less
RepliBuild's own helpers (mangled under `replibuild_force`) and the standard
library's (`_is_stdlib_internal`, and the `S[abiosd]` abbreviations). In the
templates unit, `weak_odr` is what an explicit instantiation definition
gives a member; anything it instantiates implicitly is `linkonce_odr` and is
not read. Sorted.
"""
function _hidden_explicit_instantiations(ir_path::AbstractString)::Vector{String}
    out = String[]
    std_abbrev = r"^_ZZ?N[KVRO]*S[abiosd]"
    for (s, head) in _weak_odr_symbols(ir_path)
        occursin(r"(?:^|\s)hidden(?:\s|$)", head) || continue
        occursin(r"^_ZN[KVRO]*16replibuild_force", s) && continue
        (_is_stdlib_internal(s, "") || occursin(std_abbrev, s)) && continue
        push!(out, s)
    end
    return sort!(unique!(out))
end

"Every function and alias an IR file defines with `weak_odr` linkage (an explicit instantiation's), with the words before its name (linkage, visibility)."
function _weak_odr_symbols(ir_path::AbstractString)::Vector{Tuple{String,String}}
    out = Tuple{String,String}[]
    name = raw"((?:[\w\.\$]|\\[0-9a-fA-F]{2})+|\"[^\"]*\")"
    fn = Regex("@" * name * raw"\(")
    alias = Regex("^@" * name * raw" = (.*?)\balias\b")
    for line in eachline(ir_path)
        (sym, head) = if startswith(line, "define ")
            m = match(fn, line)
            m === nothing && continue
            (m.captures[1], SubString(line, 8, m.offset - 1))
        elseif startswith(line, "@")
            m = match(alias, line)
            m === nothing && continue
            (m.captures[1], m.captures[2])
        else
            continue
        end
        occursin(r"(?:^|\s)weak_odr(?:\s|$)", head) || continue
        push!(out, (String(strip(sym, '"')), String(head)))
    end
    return out
end

"""
    record_template_instance_symbols!(config, cpp_files) -> Vector{String}

Read the templates unit's IR (compiled by `compile_to_ir` from `cpp_files`)
for the hidden definitions its explicit instantiations make
(`_hidden_explicit_instantiations`) and write them beside the unit for every
link of this build. No templates unit, or no IR for it: the sidecar is
removed and nothing is made exportable.
"""
function record_template_instance_symbols!(config::RepliBuildConfig, cpp_files::Vector{String})::Vector{String}
    path = _template_symbols_path(config)
    rm(path; force = true)
    k = findfirst(_is_template_instantiation_tu, cpp_files)
    k === nothing && return String[]
    ir = _ir_output_path(get_build_path(config), cpp_files[k])
    isfile(ir) || return String[]
    symbols = _hidden_explicit_instantiations(ir)
    mkpath(dirname(path))
    open(path, "w") do io
        JSON.print(io, symbols)
    end
    isempty(symbols) ||
        println("  templates: $(length(symbols)) hidden member(s) of $(_types_table(config)) templates instances made exportable")
    return symbols
end

"The symbols the current build's templates unit defines by explicit instantiation and hid, or none."
function _template_instance_symbols(config::RepliBuildConfig)::Set{String}
    path = _template_symbols_path(config)
    isfile(path) || return Set{String}()
    names = try
        _read_json(path)
    catch
        return Set{String}()
    end
    return names isa AbstractVector ? Set{String}(String(n) for n in names) : Set{String}()
end

# =============================================================================
# RECORDS MADE VISIBLE (`[types] records`)
# -----------------------------------------------------------------------------
# Debug info describes the types a translation unit uses. A header-only class
# that no source of the library mentions is in no unit's DWARF, standalone or
# not: Bullet's `btDefaultMotionState`, the class every Bullet application
# passes a body's pose through, is used by nothing under LinearMath,
# BulletCollision or BulletDynamics (2026-11-15). It had no type, no
# constructor and no method in the wrapper, and the Hub compiled a one-line
# file declaring a `btDefaultMotionState *` to make it appear. `[types]
# records` names such classes; a generated unit includes the headers
# (`[wrap] shim_headers`, then `[types] template_headers`) and instantiates
# `replibuild_force::record<T>(T*)` for each, which is a use of `T`. The
# unit's DWARF then carries the class's definition, and the inline-constructor
# pass forces what it declares like any other record's.
#
# It is compiled in the first pass, beside the templates TU. An entry the unit
# cannot compile (a misspelled name, a header not among the includes) is a
# build error that names it; an entry that compiled and still has no
# definition in the metadata (clang's constructor homing under plain `-g`) is
# a warning that says to build with `-fstandalone-debug`.
#
# A C library has the key too (libuv's `union uv_any_handle`, which only its
# public header mentions): the unit is C, built by the C bucket's clang, and uses
# each type through a static pointer (`_visible_c_records_unit_text`).
# =============================================================================

"Generated unit making `[types] records` visible to the DWARF."
_is_visible_records_tu(cpp_file::AbstractString)::Bool =
    basename(cpp_file) == "replibuild_records.cpp"

"""
    _visible_records_unit_text(headers, records) -> String

The unit: one `#include` per header, the helper, and one explicit
instantiation per record, each on its own line.
"""
function _visible_records_unit_text(headers::AbstractVector, records::AbstractVector)::String
    io = IOBuffer()
    println(io, "// Auto-generated by RepliBuild: the classes [types] records names, used once so the DWARF defines them")
    for h in headers
        hs = String(h)
        println(io, (startswith(hs, "<") || startswith(hs, "\"")) ? "#include $hs" : "#include \"$hs\"")
    end
    println(io)
    # `sizeof` asks for the complete type, so a name that is only declared in
    # the headers is a compile error here instead of a silent nothing.
    println(io, "namespace replibuild_force { template <class T> void record(T*) { (void)sizeof(T); } }")
    for r in records
        println(io, "template void replibuild_force::record<$r>($r*);")
    end
    return String(take!(io))
end

"The sidecar mapping each `[types] records` entry to the type the compiler says it names (`_record_spellings`)."
_records_spellings_path(config::RepliBuildConfig) = joinpath(get_cache_path(config), "replibuild_records.json")

"""
    _record_spelling_text(text, records) -> String

The records unit's text with one more line per entry, for the probe alone
(never linked): `replibuild_force::spelled<k, T>(T*)` instantiated for entry
`k` (0-based), whose debug information names the type the entry denotes the
way the library's own debug information names it (`_record_spellings`). An
alias (`using IntB = B<int>`) or a template-id spelled otherwise than the
compiler spells it (`cpp_dec_float<50>`, `Out<In<int>>`) is one type to the
compiler, and that type is what the metadata is keyed by.
"""
function _record_spelling_text(text::AbstractString, records::AbstractVector)::String
    io = IOBuffer()
    print(io, text)
    println(io, "namespace replibuild_force { template <int K, class T> void spelled(T*) {} }")
    for (k, r) in enumerate(records)
        println(io, "template void replibuild_force::spelled<$(k - 1), $r>($r*);")
    end
    return String(take!(io))
end

"Text of an LLVM metadata string (`\"…\"`, `\\XX` hex escapes) as the compiler wrote it."
_ir_md_string(s::AbstractString) =
    replace(String(s), r"\\([0-9A-Fa-f]{2})" => m -> string(Char(parse(UInt8, m[2:3]; base = 16))))

"""
    _record_spellings(ir_path) -> Dict{Int,Dict{String,Any}}

What each `replibuild_force::spelled<k, T>` of the probe's IR says `T` is,
read off its debug information: row `k` => `name` (the type's own name, as
the debug information names a record: `B<int>`, `Out<rn::In<int> >`),
`scope` (the enclosing namespaces and classes joined by `::`, `""` at global
scope, `nothing` where the chain leaves them: a local class), `kind`
(`"enum"` for an enumeration, else `"record"`) and `file` (where it is
declared). A row with no subprogram (a type with internal linkage, which
the compiler emits nothing for) has no answer.
"""
function _record_spellings(ir_path::AbstractString)::Dict{Int,Dict{String,Any}}
    nodes = Dict{Int,String}()
    for line in eachline(ir_path)
        m = match(r"^!(\d+) = (.*)$", line)
        m === nothing || (nodes[parse(Int, m.captures[1])] = String(m.captures[2]))
    end
    field(text, key) = (m = match(Regex("\\b$key: !(\\d+)"), text); m === nothing ? nothing : parse(Int, m.captures[1]))
    strfield(text, key) = (m = match(Regex("\\b$key: \"((?:[^\"\\\\]|\\\\.)*)\""), text);
                           m === nothing ? nothing : _ir_md_string(m.captures[1]))
    function scope_of(id)
        parts = String[]
        seen = Set{Int}()
        while id !== nothing
            id in seen && return nothing
            push!(seen, id)
            node = get(nodes, id, "")
            if occursin("!DINamespace(", node)
                n = strfield(node, "name")
                pushfirst!(parts, n === nothing ? "(anonymous namespace)" : n)
            elseif occursin("!DICompositeType(", node)
                n = strfield(node, "name")
                n === nothing && return nothing
                pushfirst!(parts, n)
            elseif occursin("!DIFile(", node) || occursin("!DICompileUnit(", node)
                break
            else
                return nothing                       # a function's local class
            end
            id = field(node, "scope")
        end
        return join(parts, "::")
    end
    out = Dict{Int,Dict{String,Any}}()
    for (_, node) in nodes
        (occursin("!DISubprogram(", node) &&
         occursin("linkageName: \"_ZN16replibuild_force7spelled", node)) || continue
        tp = field(node, "templateParams")
        tp === nothing && continue
        k = nothing
        ty = nothing
        for pm in eachmatch(r"!(\d+)", get(nodes, tp, ""))
            p = get(nodes, parse(Int, pm.captures[1]), "")
            if occursin("!DITemplateValueParameter(", p) && strfield(p, "name") == "K"
                v = match(r"value: i\d+ (-?\d+)", p)
                v === nothing || (k = parse(Int, v.captures[1]))
            elseif occursin("!DITemplateTypeParameter(", p) && strfield(p, "name") == "T"
                ty = field(p, "type")
            end
        end
        (k === nothing || ty === nothing) && continue
        # Through `const` and typedefs to the type itself.
        seen = Set{Int}()
        while ty !== nothing && !(ty in seen) && occursin("!DIDerivedType(", get(nodes, ty, "")) &&
              occursin(r"tag: DW_TAG_(const_type|volatile_type|typedef)\b", nodes[ty])
            push!(seen, ty)
            ty = field(nodes[ty], "baseType")
        end
        node_t = ty === nothing ? "" : get(nodes, ty, "")
        occursin("!DICompositeType(", node_t) || continue
        name = strfield(node_t, "name")
        name === nothing && continue
        fid = field(node_t, "file")
        file = ""
        if fid !== nothing
            f = get(nodes, fid, "")
            (fname, fdir) = (something(strfield(f, "filename"), ""), something(strfield(f, "directory"), ""))
            file = (isempty(fdir) || isabspath(fname)) ? fname : joinpath(fdir, fname)
        end
        sid = field(node_t, "scope")
        out[k] = Dict{String,Any}("name" => name,
                                  "scope" => sid === nothing ? "" : scope_of(sid),
                                  "kind" => occursin("tag: DW_TAG_enumeration_type", node_t) ? "enum" : "record",
                                  "file" => file)
    end
    return out
end

"""
    _record_spelling_probe(config, probe, text, records) -> Union{Nothing,Dict{String,Any}}

Compile the records unit with its `spelled` lines (`_record_spelling_text`)
to IR with debug information, and read what type each entry names
(`_record_spellings`): entry => answer. `nothing` when that compile fails,
which leaves the caller to the unit's own check.
"""
function _record_spelling_probe(config::RepliBuildConfig, probe::String, text::String,
                                records::AbstractVector)::Union{Nothing,Dict{String,Any}}
    ir = probe * ".ll"
    write(probe, _record_spelling_text(text, records))
    cc = _probe_compiler(:cpp)
    flags = get_compile_flags(config)
    incs  = include_args(config)
    defs  = ["-D$(k)=$(v)" for (k, v) in config.compile.defines]
    ok = try
        run(pipeline(ignorestatus(`$cc $flags $incs $defs -O0 -g -S -emit-llvm -o $ir $probe`),
                     stdout = devnull, stderr = devnull)).exitcode == 0 && isfile(ir)
    catch
        false
    end
    answer = ok ? _record_spellings(ir) : nothing
    rm(ir; force = true)
    answer === nothing && return nothing
    return Dict{String,Any}(String(records[k + 1]) => a for (k, a) in answer if 0 <= k < length(records))
end

"""
    generate_visible_records(config, cpp_files) -> cpp_files

Write the `[types] records` unit under the build cache and append it to
`cpp_files`. The unit is compiled first, with one more line per entry that
asks the compiler which type the entry names (`_record_spelling_probe`,
written beside the unit for `_report_invisible_records`); when it does not
compile, each record is checked alone and the build stops with the entries
that fail and the compiler's first error for each. Nothing listed returns
`cpp_files` as given. A C project's unit is `_generate_visible_c_records`'s.
"""
function generate_visible_records(config::RepliBuildConfig, cpp_files::Vector{String})::Vector{String}
    records = unique(String[String(strip(r)) for r in config.types.records])
    isempty(records) && return cpp_files
    config.wrap.language == :c && return _generate_visible_c_records(config, records, cpp_files)
    config.wrap.language == :cpp || return cpp_files
    cache_dir = get_cache_path(config)
    mkpath(cache_dir)
    unit_path = joinpath(cache_dir, "replibuild_records.cpp")
    spellings_path = _records_spellings_path(config)
    rm(spellings_path; force = true)
    headers = unique(vcat(String[String(h) for h in config.wrap.shim_headers],
                          String[String(h) for h in config.types.template_headers]))
    text = _visible_records_unit_text(headers, records)
    probe = joinpath(cache_dir, "replibuild_records_probe.cpp")
    first_error(out) = (lines = split(out, '\n'); k = findfirst(l -> occursin("error", l), lines);
                        k === nothing ? String(strip(first(out, 200))) : String(strip(lines[k])))
    # Which type each entry names, asked of the compiler in the compile that
    # checks the unit. A unit that does not compile so is checked as before.
    spellings = _record_spelling_probe(config, probe, text, records)
    (ok, out) = (true, "")
    if spellings === nothing
        write(probe, text)
        (ok, out) = _template_tu_compiles(config, probe)
    end
    if !ok
        bad = String[]
        for r in records
            write(probe, _visible_records_unit_text(headers, [r]))
            (rok, rout) = _template_tu_compiles(config, probe)
            rok || push!(bad, "  $r: $(first_error(rout))")
        end
        rm(probe; force = true)
        isempty(bad) && error("$(_types_table(config)) records: the generated unit does not compile: $(first_error(out))")
        error("$(_types_table(config)) records: $(length(bad)) entr$(length(bad) == 1 ? "y does" : "ies do") not compile " *
              "against the headers in $(_type_header_keys(config)) " *
              "($(isempty(headers) ? "none listed" : join(headers, ", "))):\n" * join(bad, "\n") *
              "\nAn entry is a class name as C++ spells it (`ns::Class`), and its header must be among those.")
    end
    rm(probe; force = true)
    _write_if_changed(unit_path, text)
    if spellings !== nothing
        open(spellings_path, "w") do io
            JSON.print(io, spellings)
        end
    end
    return vcat(cpp_files, [unit_path])
end

"""
    _visible_c_records_unit_text(headers, records) -> String

The C unit of `[types] records`: one `#include` per header, then one line per
entry, a static pointer to the type. clang describes a C type whole wherever a
unit uses it, through a pointer too, and `sizeof` makes a name the headers only
declare an error on its line. Nothing here has external linkage, so nothing can
collide with the library or be taken for its API (`_library_variables` lists
external variables only).
"""
function _visible_c_records_unit_text(headers::AbstractVector, records::AbstractVector)::String
    io = IOBuffer()
    println(io, "/* Auto-generated by RepliBuild: the types [types] records names, used once so the debug information defines them */")
    for h in headers
        hs = String(h)
        println(io, (startswith(hs, "<") || startswith(hs, "\"")) ? "#include $hs" : "#include \"$hs\"")
    end
    println(io)
    for (k, r) in enumerate(records)
        println(io, "static $r *const replibuild_record_$(k - 1) __attribute__((used)) = ($r *)(sizeof($r) ? 0 : 0);")
    end
    return String(take!(io))
end

"""
    _generate_visible_c_records(config, records, files) -> files

`generate_visible_records` for a C library: the unit is `replibuild_records.c`,
checked and compiled by the C bucket's clang with the project's flags, like
every C source of it. The headers are the C++ unit's (`[wrap] shim_headers`, then
`[types] template_headers`), and so is the error for an entry that does not
compile.
"""
function _generate_visible_c_records(config::RepliBuildConfig, records::Vector{String},
                                     files::Vector{String})::Vector{String}
    cache_dir = get_cache_path(config)
    mkpath(cache_dir)
    headers = unique(vcat(String[String(h) for h in config.wrap.shim_headers],
                          String[String(h) for h in config.types.template_headers]))
    probe = joinpath(cache_dir, "replibuild_records_probe.c")
    first_error(out) = (lines = split(out, '\n'); k = findfirst(l -> occursin("error", l), lines);
                        k === nothing ? String(strip(first(out, 200))) : String(strip(lines[k])))
    text = _visible_c_records_unit_text(headers, records)
    (ok, out) = _header_sources_probe(config, probe, text)
    bad = String[]
    ok || for r in records
        (rok, rout) = _header_sources_probe(config, probe, _visible_c_records_unit_text(headers, [r]))
        rok || push!(bad, "  $r: $(first_error(rout))")
    end
    rm(probe; force = true)
    table = _types_table(config)
    ok || isempty(bad) || error("$table records: $(length(bad)) entr$(length(bad) == 1 ? "y does" : "ies do") not compile " *
        "against the headers in $(_type_header_keys(config)) " *
        "($(isempty(headers) ? "none listed" : join(headers, ", "))):\n" * join(bad, "\n") *
        "\nAn entry is a type name as C spells it (`name_t`, `struct name`, `union name`, `enum name`), and its " *
        "header must be among those.")
    ok || error("$table records: the generated unit does not compile: $(first_error(out))")
    unit_path = joinpath(cache_dir, "replibuild_records.c")
    _write_if_changed(unit_path, text)
    return vcat(files, [unit_path])
end

"The name in a C type entry of `[types] records`: `union uv_any_req` → `uv_any_req`."
_c_record_name(entry::AbstractString)::String =
    String(strip(replace(strip(String(entry)), r"^(?:struct|union|enum)\s+" => "")))

"""
    _c_record_keys(metadata, entry) -> Union{Nothing,Vector{String}}

The `struct_definitions` keys the C type `entry` of `[types] records` names: its
own name, or the type its typedef names (`type_typedefs`), an enum's under
`__enum__`. Empty for a typedef of a number or a pointer, which the metadata
describes and which has no definition; `nothing` where it describes no such type.
"""
function _c_record_keys(metadata::AbstractDict, entry::AbstractString)::Union{Nothing,Vector{String}}
    defs = get(metadata, "struct_definitions", Dict{String,Any}())
    keys_of(n) = String[k for k in (n, "__enum__" * n) if haskey(defs, k)]
    name = _c_record_name(entry)
    own = keys_of(name)
    isempty(own) || return own
    # `struct X` is a tag, which no typedef's name is.
    name == strip(entry) || return nothing
    targets = get(get(metadata, "type_typedefs", Dict{String,Any}()), name, Any[])
    found = String[k for t in targets if t isa AbstractString for k in keys_of(t)]
    isempty(found) || return found
    return any(t -> t isa AbstractDict, targets) ? found : nothing
end

"`_report_invisible_records` for a C library: says which entries a system header declares, and warns of those not described."
function _report_invisible_c_records(config::RepliBuildConfig, metadata::AbstractDict)::Vector{String}
    defs = get(metadata, "struct_definitions", Dict{String,Any}())
    entries = unique(String[String(strip(r)) for r in config.types.records])
    keys_of = Dict(r => _c_record_keys(metadata, r) for r in entries)
    system = String[r for r in entries
                    if any(k -> get(defs[k], "toolchain", false) == true, something(keys_of[r], String[]))]
    isempty(system) || println("  types: declared in a system header: $(join(system, ", "))")
    missing_defs = String[r for r in entries if keys_of[r] === nothing]
    isempty(missing_defs) || @warn """
        $(_types_table(config)) records: $(length(missing_defs)) type(s) compiled into the build and have no definition \
        in its debug info: $(join(missing_defs, ", ")).
        An entry names a struct, union or enum, or a typedef. A type of C itself (`int`) needs no entry, and a type \
        of a system header is left out where RepliBuild does not lay out a part of it, or keeps it out of every \
        wrapper (`div_t`).
        """
    return missing_defs
end

"The bare name DWARF keys a record by: `ns::Outer::Inner<int>` → `Inner<int>`."
function _record_bare_name(spelling::AbstractString)::String
    s = String(strip(spelling))
    depth = 0
    cut = 0
    i = firstindex(s)
    while i <= lastindex(s)
        c = s[i]
        if c == '<'
            depth += 1
        elseif c == '>'
            depth = max(0, depth - 1)
        elseif depth == 0 && c == ':' && i < lastindex(s) && s[nextind(s, i)] == ':'
            cut = nextind(s, i)
        end
        i = nextind(s, i)
    end
    return cut == 0 ? s : String(s[nextind(s, cut):end])
end

"""
    _record_defined(struct_defs, spelled) -> Bool

Does the metadata define the type the compiler said an entry names
(`_record_spellings`)? A record is keyed by its name, or by `scope::name`
where one bare name was split by scope (`_scope_shared_names!`), an enum the
same under `__enum__`. A bare key whose definition states its scopes
(`scope`, `scopes`) counts only when the entry's scope is among them: that
key is another type of the same name.
"""
function _record_defined(struct_defs::AbstractDict, spelled::AbstractDict)::Bool
    name = String(spelled["name"])
    scope = get(spelled, "scope", nothing)
    prefix = get(spelled, "kind", "record") == "enum" ? "__enum__" : ""
    if scope isa AbstractString && !isempty(scope)
        haskey(struct_defs, prefix * scope * "::" * name) && return true
    end
    def = get(struct_defs, prefix * name, nothing)
    def isa AbstractDict || return false
    (scope isa AbstractString) || return true
    stated = Set{String}(String(s) for s in get(def, "scopes", Any[]) if s isa AbstractString)
    s0 = get(def, "scope", nothing)
    s0 isa AbstractString && push!(stated, s0)
    return isempty(stated) || scope in stated
end

"""
    _invisible_records(records, struct_defs; spellings = nothing) -> Vector{String}

The `[types] records` entries the metadata has no definition for, as written.
An entry is looked up as the type the compiler said it names (`spellings`,
from `_record_spelling_probe`: an alias, or a template-id spelled otherwise
than the debug information spells it, is the type it denotes); an entry the
compiler gave no answer for, by the bare name of its own text.
"""
function _invisible_records(records, struct_defs::AbstractDict; spellings = nothing)
    out = String[]
    for r in records
        rs = String(strip(String(r)))
        spelled = spellings isa AbstractDict ? get(spellings, rs, nothing) : nothing
        found = spelled isa AbstractDict ? _record_defined(struct_defs, spelled) :
                                           haskey(struct_defs, _record_bare_name(rs))
        found || push!(out, String(r))
    end
    return out
end

"The `[types] records` answers `generate_visible_records` wrote beside its unit, or `nothing`."
function _read_record_spellings(config::RepliBuildConfig)
    path = _records_spellings_path(config)
    isfile(path) || return nothing
    s = try
        _read_json(path)
    catch
        nothing
    end
    return s isa AbstractDict ? s : nothing
end

"Does the project already ask for every class's full definition in its debug info?"
_full_class_debug_info(config::RepliBuildConfig) =
    any(f -> f == "-fstandalone-debug" || f == "-fno-use-ctor-homing", get_compile_flags(config))

"Warn, by name, about `[types] records` entries the build compiled and the DWARF still does not define."
function _report_invisible_records(config::RepliBuildConfig, metadata_path::AbstractString)
    isempty(config.types.records) && return String[]
    config.wrap.language == :c && return _report_invisible_c_records(config, _read_json(metadata_path))
    config.wrap.language == :cpp || return String[]
    spellings = _read_record_spellings(config)
    missing_defs = _invisible_records(config.types.records,
                                      get(_read_json(metadata_path), "struct_definitions", Dict{String,Any}());
                                      spellings = spellings)
    isempty(missing_defs) && return missing_defs
    # What is true of each: a type declared in a system or toolchain header is
    # kept by the metadata only where the surface crosses it by value, and
    # constructor homing is the reason only where the build does not ask for
    # every class's definition already.
    toolchain = String[]
    homed = String[]
    for r in missing_defs
        a = spellings === nothing ? nothing : get(spellings, String(strip(r)), nothing)
        (a isa AbstractDict && _is_system_decl_file(String(get(a, "file", "")))) ? push!(toolchain, r) : push!(homed, r)
    end
    isempty(toolchain) || @warn """
        $(_types_table(config)) records: $(length(toolchain)) class(es) declared in a system or toolchain header are not in \
        the metadata: $(join(toolchain, ", ")).
        The build keeps the layout of such a class only where an exported function or global holds or passes \
        it by value; listing it in $(_types_table(config)) records does not make it the library's own.
        """
    if !isempty(homed)
        where_flags = config.graph === nothing ? "[compile] flags" :
                      "the CMake project's C++ flags ([graph] options: `-DCMAKE_CXX_FLAGS=…`, with " *
                      "`-DCMAKE_CXX_COMPILER=clang++`, since CMake tries the flags with its own compiler)"
        advice = _full_class_debug_info(config) ?
            "The build already asks for every class's definition (`-fstandalone-debug` or " *
            "`-fno-use-ctor-homing` is in $where_flags), so constructor homing is not the reason: the " *
            "build's debug information describes the class and the metadata did not keep it." :
            "Under clang's default `-g` a class with a constructor is defined only where a constructor of " *
            "it is emitted (constructor homing). Add `-fstandalone-debug` (or `-Xclang -fno-use-ctor-homing`) " *
            "to $where_flags."
        @warn """
            $(_types_table(config)) records: $(length(homed)) class(es) compiled into the build and still have no \
            definition in its debug info: $(join(homed, ", ")).
            $advice
            """
    end
    return missing_defs
end

# =============================================================================
# FUNCTIONS THE RECIPE NAMES (`[types] instantiate`)
# -----------------------------------------------------------------------------
# A function template has no code until something names a specialization of
# it, and an inline function none until something calls it. A library made of
# headers (Boost.Math) or a function the library's own sources never call
# (Jolt's `JPH::RegisterTypes()`) is therefore absent from the library: no
# symbol, no DWARF. The Hub compiled a hand-written file per such package
# (`template RB_API double boost::math::tgamma<double>(double);`, 36 lines in
# boostmath's). `[types] instantiate` names the functions instead, one C++
# spelling per entry, with an optional parameter list to pick one overload:
#
#     instantiate = ["boost::math::tgamma<double>",
#                    "boost::math::pdf<double, Pol>(const D&, const double&)",
#                    "boost::math::normal_distribution<double, Pol>::mean() const",
#                    "JPH::RegisterTypes"]
#
# A generated unit (`replibuild_instantiate.cpp`) includes `[wrap]
# shim_headers` then `[types] template_headers` and holds one line per entry:
# the function's ADDRESS in a `used` constant, which odr-uses it, so clang
# emits its definition and debug info into the unit under the function's own
# mangled name, and the ordinary extraction wraps it like any function. The
# return type is never written: with no parameter list `&NAME` is the one
# function the name identifies; with one, `replibuild_force::instance<A...>`
# picks the overload taking exactly (A...), its return type deduced, as the
# forced unit's `args<A...>` does for inline members. A `const` after the
# list asks for the const member function.
#
# The unit is compiled in the FIRST pass, beside the templates and records
# units, so the first extraction sees the functions. Its definitions are
# inline (`linkonce_odr`) and hidden under `-fvisibility=hidden` like every
# inline function, so the symbols its rows name are written beside it
# (`_instantiated_symbols`) and made exportable at link with the forced
# unit's (`_forced_exportable_ir`). Every helper the unit writes is internal
# (`replibuild_instance_<k>`) or under `replibuild_force::`, which
# `extract_symbols_from_binary` keeps out of the API.
#
# An entry is the recipe's own line, so anything wrong with it is a BUILD
# ERROR naming it, never a skipped row: a spelling that does not compile, a
# name that is several overloads (add the parameter list), a parameter list
# no overload takes, a virtual member (no address to take: its definition
# comes with the class's virtual table), a function the headers only
# declare (the library's sources define it, or nothing does), a constructor
# that is no template (the build defines a visible class's inline constructors
# itself), a destructor (no address). The include block is compiled alone first, and a
# unit whose headers define a function with external linkage is refused:
# linked beside the library's own unit it would define it twice.
#
# Two kinds of function have no address to take, and their rows make a call
# instead, in a function of the unit that is never called
# (`_NAMED_BY_USE_PREAMBLE`), so the compiler says what the entry names:
#
# - A constructor template's instance: `ct::Box::Box(const int&)`. The row is
#   C++'s own explicit instantiation, `template ct::Box::Box(const int&);`,
#   which deduces the template arguments from the parameter list and refuses
#   any other list (C++ has no way to write a constructor's template
#   arguments, so an entry has none). The call is in the probe alone, and
#   says which symbol the instance is.
# - A friend defined inside its class (`mini::operator==(const mini::Day&,
#   const mini::Day&)`): no qualified name finds one, only a call with an
#   argument of the class. The entry is spelled as any function of the
#   namespace, and the call is tried where the name is not found.
#
# C++ only: a C project and a Rust project refuse the key at load
# (`ConfigurationManager._check_instantiate`), and a graph recipe refuses the
# whole section: each of its libraries has a table of its own,
# `[graph.types.<target>]`, compiled into that library by the same functions
# (`generate_type_units`).
# =============================================================================

"Generated unit emitting the functions `[types] instantiate` names."
_is_instantiate_tu(cpp_file::AbstractString)::Bool =
    basename(cpp_file) == "replibuild_instantiate.cpp"

"The unit `generate_instantiated_functions` writes."
_instantiate_unit_path(config::RepliBuildConfig) = joinpath(get_cache_path(config), "replibuild_instantiate.cpp")

"The sidecar naming the symbols the unit's rows define, read at link time (`_instantiated_symbols`)."
_instantiate_symbols_path(config::RepliBuildConfig) = joinpath(get_cache_path(config), "replibuild_instantiate.json")

"The sidecar naming each entry's symbols, for the reports that name an entry no wrapper function calls (`_instantiated_entries`)."
_instantiate_entries_path(config::RepliBuildConfig) = joinpath(get_cache_path(config), "replibuild_instantiate_entries.json")

"""
    _parse_instance_entry(entry) -> NamedTuple or String

One `[types] instantiate` entry read as `(name, params, isconst, ref)`: the
function's qualified name as written, its parameter list's text (`nothing`
when the entry has none, `""` for `()` and `(void)`), whether `const`
follows the list, and the ref-qualifier after that (`"&"`, `"&&"`, else `""`). A trailing `noexcept` is dropped: it does not pick an
overload. The parameter list is the last parenthesised group at the end of
the entry, unless it closes an operator's name (`C::operator()` has none,
`C::operator()(int)` has `(int)`). A `String` says what is wrong with the
entry.
"""
function _parse_instance_entry(entry::AbstractString)
    s = String(strip(entry))
    isempty(s) && return "an empty entry"
    occursin('\n', s) && return "an entry spans more than one line"
    s = String(rstrip(replace(s, r"\s+noexcept\s*$" => "")))
    (s, ref) = _cut_ref_qualifier(s)
    isconst = false
    m = match(r"\)\s*const\s*$", s)
    if m !== nothing
        isconst = true
        s = String(rstrip(s[1:m.offset]))
    end
    if !endswith(s, ")")
        (isconst || occursin(r"\sconst$", s)) && return "`const` follows no parameter list"
        return (name = s, params = nothing, isconst = false, ref = "")
    end
    depth = 0
    open_at = 0
    i = lastindex(s)
    while i >= firstindex(s)
        c = s[i]
        if c == ')'
            depth += 1
        elseif c == '('
            depth -= 1
            if depth == 0
                open_at = i
                break
            end
        end
        i = prevind(s, i)
    end
    open_at == 0 && return "its parentheses do not balance"
    head = String(rstrip(s[1:prevind(s, open_at)]))
    if endswith(head, "operator")
        # `operator()`: the group is the operator's name, not a parameter list.
        isconst && return "`const` follows no parameter list"
        isempty(ref) || return "`$ref` follows no parameter list"
        return (name = s, params = nothing, isconst = false, ref = "")
    end
    isempty(head) && return "no function name before the parameter list"
    params = String(strip(s[nextind(s, open_at):prevind(s, lastindex(s))]))
    params == "void" && (params = "")
    return (name = head, params = params, isconst = isconst, ref = ref)
end

"The C++ preamble of the instantiate unit: the overload-selecting address helper."
const _INSTANTIATE_PREAMBLE = raw"""
// ── Functions [types] instantiate names (see generate_instantiated_functions) ─
// Never called. `instance<A...>::m(&f)` picks, out of `f`'s overload set, the
// function or member taking exactly (A...) (a static member through the plain
// function pointer overload) and `mc` the `const` member, with the return
// type deduced. Taking the address odr-uses the function, so clang emits its
// definition into this unit, and the `used` constant holding the address
// keeps that definition through every optimisation.
namespace replibuild_force {

template <class... A> struct instance {
    template <class R, class C>
    static constexpr auto m(R (C::*f)(A...)) -> R (C::*)(A...) { return f; }
    template <class R>
    static constexpr auto m(R (*f)(A...)) -> R (*)(A...) { return f; }
    template <class R, class C>
    static constexpr auto mc(R (C::*f)(A...) const) -> R (C::*)(A...) const { return f; }
};

}  // namespace replibuild_force
#define RB_INSTANCE __attribute__((used)) static const auto
"""

"""
The C++ a generated unit writes once one of its rows names a member with a
ref-qualifier (`f() &`, `f() &&`, `f() const &`): the type of such a member's
address holds the qualifier, which neither `instance` nor `args` accepts.
Written only then, so every other unit is byte for byte as it was.
"""
const _REF_MEMBER_PREAMBLE = raw"""
// ── Members with a ref-qualifier ────────────────────────────────────────────
// `refargs<A...>::m(&T::f)` picks the member taking exactly (A...) declared
// with `&`, `mc` the `const &` one, `mr` the `&&` one, `mcr` the `const &&` one.
namespace replibuild_force {
template <class... A> struct refargs {
    template <class R, class C>
    static constexpr auto m(R (C::*f)(A...) &) -> R (C::*)(A...) & { return f; }
    template <class R, class C>
    static constexpr auto mc(R (C::*f)(A...) const &) -> R (C::*)(A...) const & { return f; }
    template <class R, class C>
    static constexpr auto mr(R (C::*f)(A...) &&) -> R (C::*)(A...) && { return f; }
    template <class R, class C>
    static constexpr auto mcr(R (C::*f)(A...) const &&) -> R (C::*)(A...) const && { return f; }
};
}  // namespace replibuild_force
"""

"The same for a row that names such a member through a call (`_pick_definition`), after `_OVERLOAD_PICK_PREAMBLE`."
const _REF_PICK_PREAMBLE = raw"""
namespace replibuild_force {
template <class R, class C, class... A> struct pick_exact_ref {
    typedef typename pick_cret<R>::type K;
    static constexpr auto m(R (C::*f)(A...) &) -> R (C::*)(A...) & { return f; }
    static constexpr auto m(K (C::*f)(A...) &) -> K (C::*)(A...) & { return f; }
    static constexpr auto mc(R (C::*f)(A...) const &) -> R (C::*)(A...) const & { return f; }
    static constexpr auto mc(K (C::*f)(A...) const &) -> K (C::*)(A...) const & { return f; }
    static constexpr auto mr(R (C::*f)(A...) &&) -> R (C::*)(A...) && { return f; }
    static constexpr auto mr(K (C::*f)(A...) &&) -> K (C::*)(A...) && { return f; }
    static constexpr auto mcr(R (C::*f)(A...) const &&) -> R (C::*)(A...) const && { return f; }
    static constexpr auto mcr(K (C::*f)(A...) const &&) -> K (C::*)(A...) const && { return f; }
};
}  // namespace replibuild_force
"""

"Which overload of `args`, `instance` or `refargs` takes a member's address: `m`, `mc` for `const`, `mr` and `mcr` for `&&`."
_member_selector(isconst::Bool, ref::AbstractString) = (isconst ? "mc" : "m") * (ref == "&&" ? "r" : "")

"""
The C++ a generated unit writes once one of its rows names its function
through a call (`_pick_definition`): a row of the instantiate unit or of the
forced unit whose overload set also holds a function template.
"""
const _OVERLOAD_PICK_PREAMBLE = raw"""
// ── A plain overload beside a function template (see _pick_definition) ──────
// `args<A...>::m(&f)` deduces the return type from the address of `f`'s
// overload set, and C++ deduces nothing from a set that holds a function
// template ([temp.deduct.call]): the row's own helper tries that first, then
// `pick_exact`, whose parameter is the whole function type. Its return type
// is the type of a call with arguments of exactly the parameter types, which
// reaches the plain overload (a template instance can only tie with it, and a
// tie goes to the function that is no template), and converting the address
// to that type picks the function out of the set ([over.over]). A call drops
// the `const` of a returned scalar, which the function's type keeps: the
// second overload of each puts it back. Never called.
namespace replibuild_force {
template <class T> T&& pick_val();
struct pick_never;
struct pick_none {};
template <class R> struct pick_cret { typedef const R type; };
template <class R> struct pick_cret<const R> { typedef pick_never type; };
template <class R> struct pick_cret<R&> { typedef pick_never type; };
template <class R> struct pick_cret<R&&> { typedef pick_never type; };
template <> struct pick_cret<void> { typedef pick_never type; };
template <class R, class C, class... A> struct pick_exact {
    typedef typename pick_cret<R>::type K;
    static constexpr auto m(R (C::*f)(A...)) -> R (C::*)(A...) { return f; }
    static constexpr auto m(K (C::*f)(A...)) -> K (C::*)(A...) { return f; }
    static constexpr auto m(R (*f)(A...)) -> R (*)(A...) { return f; }
    static constexpr auto m(K (*f)(A...)) -> K (*)(A...) { return f; }
    static constexpr auto mc(R (C::*f)(A...) const) -> R (C::*)(A...) const { return f; }
    static constexpr auto mc(K (C::*f)(A...) const) -> K (C::*)(A...) const { return f; }
};
}  // namespace replibuild_force
#define RB_PICK_RETURNS(...) -> decltype(__VA_ARGS__) { return __VA_ARGS__; }
"""

"A name written inside `namespace replibuild_force`, qualified from the global namespace so no helper there hides it."
_global_name(name::AbstractString) = startswith(name, "::") ? String(name) : "::" * String(name)

"""
    _split_qualified(name) -> (scope, last)

A qualified function name cut where its last component starts: at
`::operator` (whose token may hold `<` or `::`-free punctuation), else at the
last `::` outside template arguments and parentheses. `scope` is `nothing`
for a name with none.
"""
function _split_qualified(name::AbstractString)
    s = String(name)
    depth = 0
    cut = 0                      # index of the first ':' of the last depth-0 `::`
    i = firstindex(s)
    while i <= lastindex(s)
        c = s[i]
        if depth == 0 && (i == firstindex(s) || s[prevind(s, i)] == ':') &&
           occursin(r"^operator\b", SubString(s, i))
            break
        elseif c in ('<', '(', '[')
            depth += 1
        elseif c in ('>', ')', ']')
            depth = max(depth - 1, 0)
        elseif c == ':' && depth == 0 && i < lastindex(s) && s[nextind(s, i)] == ':'
            cut = i
            i = nextind(s, i)
        end
        i = nextind(s, i)
    end
    cut == 0 && return (nothing, s)
    return (String(s[1:prevind(s, cut)]), String(s[nextind(s, cut, 2):end]))
end

"""
The C++ the instantiate unit writes once one of its rows names a function by
calling it (`_use_line`): a friend defined in its class, or in the probe a
constructor template's instance.
"""
const _NAMED_BY_USE_PREAMBLE = raw"""
// ── Functions named by a call (a friend defined in its class, a constructor) ─
// Never called. `id<T>` lets any type spelling (a function pointer, an array)
// stand in a declarator.
#include <new>
namespace replibuild_force { template <class T> using id = T; }
"""

"""
    _use_line(k, p, form) -> String

The function of the unit through which row `k` names what its entry `p`
means, with parameters of exactly the entry's types: for `form = :friend` an
unqualified call, which argument-dependent lookup resolves, and for `:ctor` a
placement `new` of the entry's class. One line, no newline. A friend's stays
in the library's unit, unoptimised, so that the friend is a function of its
own there and not a body inlined into it.
"""
function _use_line(k::Integer, p, form::Symbol)::String
    params = isempty(p.params) ? String[] : _split_depth0_commas(p.params)
    decl = String["id<$t> a$(i - 1)" for (i, t) in enumerate(params)]
    args = join(("static_cast<id<$t>&&>(a$(i - 1))" for (i, t) in enumerate(params)), ", ")
    (scope, last) = _split_qualified(p.name)
    if form === :ctor
        return "namespace replibuild_force { __attribute__((used)) static void replibuild_use_$(k)" *
               "($(join(vcat(["void* p"], decl), ", "))) { ::new (p) $(_global_name(scope))($args); } }"
    end
    return "namespace replibuild_force { __attribute__((used, noinline, optnone)) static void replibuild_use_$(k)" *
           "($(join(decl, ", "))) { (void)$last($args); } }"
end

"""
    _pick_definition(fn, helper, sel, name; scope, kind, ref = "") -> String

The function template `replibuild_force::<fn>` a row's constant calls with
the row's parameter types (`fn<A...>(0)`) when the address of `name`'s
overload set deduces no return type, because the set holds a function
template (`_OVERLOAD_PICK_PREAMBLE`). Its first overload is the row as it
was (`helper<A...>::sel(&name)`), and wins wherever that compiles: a row
that compiles without this names the same function with it. Its second names
the function through a call with arguments of exactly `A...`: on an object of
`scope` (`kind = :member`; `const` for `sel == "mc"`; a static member is
called the same way; as an rvalue for `ref == "&&"`), or on no object
(`kind = :free`). One line.
"""
function _pick_definition(fn::AbstractString, helper::AbstractString, sel::AbstractString,
                          name::AbstractString; scope::Union{Nothing,AbstractString}, kind::Symbol,
                          ref::AbstractString = "")::String
    q = _global_name(name)
    a = "$helper<Z...>::$sel(&$q)"
    b = if kind === :member
        (cls, last) = (_global_name(scope), _split_qualified(name)[2])
        obj = (startswith(sel, "mc") ? "const " : "") * cls * (ref == "&&" ? "&&" : "&")
        "$(isempty(ref) ? "pick_exact" : "pick_exact_ref")<decltype(pick_val< $obj>().$last(pick_val<Z>()...)), $cls, Z...>::$sel(&$q)"
    else
        "pick_exact<decltype($q(pick_val<Z>()...)), pick_none, Z...>::m(&$q)"
    end
    return "namespace replibuild_force { template <class... Z> constexpr auto $fn(int) RB_PICK_RETURNS($a) " *
           "template <class... Z> constexpr auto $fn(long) RB_PICK_RETURNS($b) }"
end

"Did taking a row's address fail because no return type could be deduced (the overload set holds a function template)?"
_address_deduction_failed(why::AbstractString) = occursin(r"no matching function for call to '(m|mc|mr|mcr)'", why)

"""
    _pick_notes(output, path) -> Dict{Int,String}

For each row of the unit at `path` written by `_pick_definition`, why its
function could not be named through a call, from the reason the compiler
gave for setting aside the helper's second overload (`substitution failure
[with …]: <reason>`; the rightmost candidate on the line). Said for a
reader: a conversion that found no function of the stated type means the
call reached a function of another type (a `const` member where the entry
has none, a template instance taking other parameters).
"""
function _pick_notes(output::AbstractString, path::AbstractString)::Dict{Int,String}
    best = Dict{Int,Tuple{Int,String}}()
    unit = basename(path)
    for line in split(output, '\n')
        m = match(r"^(.*?):(\d+):(\d+): note: candidate template ignored: substitution failure(?: \[with [^\]]*\])?: (.*)$", line)
        m === nothing && continue
        basename(String(m.captures[1])) == unit || continue
        (ln, col) = (parse(Int, m.captures[2]), parse(Int, m.captures[3]))
        (haskey(best, ln) && best[ln][1] >= col) && continue
        best[ln] = (col, String(strip(m.captures[4])))
    end
    return Dict{Int,String}(ln => (_address_deduction_failed(why) ?
                                   "it reaches a function of another type" : why)
                            for (ln, (_, why)) in best)
end

"One entry's line in the unit: the function's address, held by a `used` constant. `pick` (`:member` or `:free`) names it through a call (`_pick_definition`), `:friend` and `:ctor` by using it (`_use_line`; a constructor's use in the `probe` alone)."
function _instance_line(k::Integer, entry::AbstractString, p; pick::Union{Nothing,Symbol} = nothing,
                        probe::Bool = false)::String
    pick === :friend && return "$(_use_line(k, p, :friend))   // $(entry)"
    pick === :ctor && return (probe ? _use_line(k, p, :ctor) * " " : "") * "template $(p.name)($(p.params));   // $(entry)"
    sel = _member_selector(p.isconst, p.ref)
    helper = isempty(p.ref) ? "instance" : "refargs"
    if p.params !== nothing && pick !== nothing
        fn = "pick_instance_$(k)"
        def = _pick_definition(fn, helper, sel, p.name; scope = _split_qualified(p.name)[1], kind = pick, ref = p.ref)
        return "$def RB_INSTANCE replibuild_instance_$(k) = replibuild_force::$fn<$(p.params)>(0);   // $(entry)"
    end
    target = p.params === nothing ? "&$(p.name)" : "replibuild_force::$helper<$(p.params)>::$sel(&$(p.name))"
    return "RB_INSTANCE replibuild_instance_$(k) = $(target);   // $(entry)"
end

"""
    _instantiate_unit_text(headers, entries) -> String

The unit: one `#include` per header (a name in `<…>` or quotes as is,
anything else quoted), the preamble, and one line per `(entry, parsed)` pair,
numbered from 0 in order. Every row is exactly one line, which is how a
compiler diagnostic is traced back to its entry (`_instance_row_of_line`).
`picks` maps a row (0-based) to how its function is named through a call
(`_instance_line`); with one, the preamble of those rows follows the unit's.
"""
function _instantiate_unit_text(headers::AbstractVector, entries::AbstractVector;
                                picks::AbstractDict = Dict{Int,Symbol}(), probe::Bool = false)::String
    io = IOBuffer()
    println(io, "// Auto-generated by RepliBuild: the functions [types] instantiate names, each emitted with its definition")
    for h in headers
        hs = String(h)
        println(io, (startswith(hs, "<") || startswith(hs, "\"")) ? "#include $hs" : "#include \"$hs\"")
    end
    println(io)
    print(io, _INSTANTIATE_PREAMBLE)
    println(io)
    if any(((_, p),) -> !isempty(p.ref), entries)
        print(io, _REF_MEMBER_PREAMBLE)
        println(io)
    end
    called = Int[k for (k, how) in picks if how in (:member, :free)]
    if any(how -> how === :friend || (probe && how === :ctor), values(picks))
        print(io, _NAMED_BY_USE_PREAMBLE)
        println(io)
    end
    if !isempty(called)
        print(io, _OVERLOAD_PICK_PREAMBLE)
        println(io)
        if any(k -> !isempty(entries[k + 1][2].ref), called)
            print(io, _REF_PICK_PREAMBLE)
            println(io)
        end
    end
    for (k, (entry, p)) in enumerate(entries)
        println(io, _instance_line(k - 1, entry, p; pick = get(picks, k - 1, nothing), probe = probe))
    end
    return String(take!(io))
end

"The row (0-based) each line of the unit states: line number => row."
function _instance_row_of_line(text::AbstractString)::Dict{Int,Int}
    rows = Dict{Int,Int}()
    for (i, line) in enumerate(split(text, '\n'))
        # A row named through a call starts with its helper's definition.
        m = match(r"^(?:namespace replibuild_force \{ .*? \} )?RB_INSTANCE replibuild_instance_(\d+) = ", line)
        # ...and one named by a use is that use's function (`_use_line`).
        m === nothing && (m = match(r"^namespace replibuild_force \{ __attribute__\(\([^)]*\)\) static void replibuild_use_(\d+)\(", line))
        m === nothing || (rows[i] = parse(Int, m.captures[1]))
    end
    return rows
end

"""
    _instance_kinds(config, cache_dir, headers, rows) -> Dict{Int,Symbol}

For each row (0-based => parsed entry) to be named through a call
(`_pick_definition`), whether its function is called on an object
(`:member`: the scope of its name is a type, a class or a typedef of one) or
on none (`:free`: a namespace, or no scope). Asked of the compiler, one line
per row (`typedef <scope> …;`), since `ns::f` and `C::f` are spelled alike.
A `const` entry is a member, and so is one with a ref-qualifier.
"""
function _instance_kinds(config::RepliBuildConfig, cache_dir::AbstractString, headers::AbstractVector,
                         rows::AbstractDict)::Dict{Int,Symbol}
    kinds = Dict{Int,Symbol}()
    asked = Dict{Int,String}()
    for (r, p) in rows
        scope = _split_qualified(p.name)[1]
        if p.isconst || !isempty(p.ref)
            kinds[r] = :member
        elseif scope === nothing
            kinds[r] = :free
        else
            asked[r] = scope
        end
    end
    isempty(asked) && return kinds
    io = IOBuffer()
    for h in headers
        hs = String(h)
        println(io, (startswith(hs, "<") || startswith(hs, "\"")) ? "#include $hs" : "#include \"$hs\"")
    end
    line_of = Dict{Int,Int}()
    n = length(headers)
    for (k, r) in enumerate(sort!(collect(keys(asked))))
        println(io, "typedef $(asked[r]) replibuild_kind_$(r);")
        line_of[r] = n + k
    end
    path = joinpath(cache_dir, "replibuild_instantiate_kinds.cpp")
    (ok, out) = _unit_probe(config, path, String(take!(io)))
    rm(path; force = true)
    bad = ok ? Dict{Int,String}() : _unit_bad_lines(out, path)
    for (r, line) in line_of
        kinds[r] = haskey(bad, line) ? :free : :member
    end
    return kinds
end

"""
    _instance_symbols(ir_path) -> Dict{Int,Vector{String}}

What each row's constant holds, read off the unit's IR: row => the symbols
its initializer names. A function pointer names its function; a member
pointer to a non-virtual member names it inside a `ptrtoint`; a member
pointer to a virtual one is a vtable offset and names nothing.

The constant's own name carries the ABI tags of its type after the row
number: a function whose type names `std::string` is held in
`_ZL21replibuild_instance_0B5cxx11` under libstdc++ (`_forced_row_constant`).
Read without the tag, such a row had no symbols and was refused as a virtual
member.
"""
function _instance_symbols(ir_path::AbstractString)::Dict{Int,Vector{String}}
    out = Dict{Int,Vector{String}}()
    sym = r"@((?:[\w\.\$]|\\[0-9a-fA-F]{2})+|\"[^\"]*\")"
    for line in eachline(ir_path)
        startswith(line, "@_ZL") || continue
        m = match(r"^@([\w\.\$]+) = [^=]*?(?:constant|global) (.*)$", line)
        m === nothing && continue
        k = _forced_row_constant(m.captures[1], "replibuild_instance_")
        k === nothing && continue
        names = String[String(strip(x.captures[1], '"')) for x in eachmatch(sym, m.captures[2])]
        out[k] = unique!(names)
    end
    return out
end

"""
    _use_row_symbols(ir_path, rows) -> Dict{Int,Tuple{Vector{String},String}}

What each row named by a use names (`rows`: 0-based row => `(parsed entry,
form)`), read off the probe's IR: `(symbols, why)`, `why` saying what is wrong
where there is no symbol.

A constructor's use calls the constructor the compiler chose, and it is the
entry's when it is one the unit instantiates explicitly (`weak_odr`); both of
its variants the unit defines are the row's. The probe is compiled without
LLVM's passes for this, since an `always_inline` constructor is otherwise gone
from its own use. A friend's use names the friend, the arguments' copies and
their destructors: the friend is the one whose name is the entry's, in the
entry's namespace (inline namespaces aside), and whose parameters are exactly
the use's own, both as the demangler spells them.
"""
function _use_row_symbols(ir_path::AbstractString, rows::AbstractDict; demangle = _demangle)
    out = Dict{Int,Tuple{Vector{String},String}}()
    isempty(rows) && return out
    (defined, _, _) = _ir_symbol_graph(ir_path)
    explicit = Set{String}(s for (s, _) in _weak_odr_symbols(ir_path))
    stem = "_ZN16replibuild_forceL"
    parameters(dm) = begin
        (open, _) = _param_list_paren(dm)
        close = open == 0 ? 0 : _matching_paren(dm, open)
        close == 0 && return nothing
        inner = strip(dm[nextind(dm, open):prevind(dm, close)])
        isempty(inner) ? String[] : _split_depth0_commas(inner)
    end
    bare(t) = (k = startswith(t, "operator") ? nothing : findfirst('<', t); k === nothing ? String(t) : String(t[1:prevind(t, k)]))
    # `ns::f` names `ns::v1::f`: the written scopes in order, all of them.
    within(written, real) = (i = 1; for r in real; i <= length(written) && r == written[i] && (i += 1); end; i > length(written))
    for (sym, refs) in defined
        startswith(sym, stem) || continue
        a = _source_name_at(sym, ncodeunits(stem) + 1)
        m = a === nothing ? nothing : match(r"^replibuild_use_(\d+)$", a[1])
        m === nothing && continue
        k = parse(Int, m.captures[1])
        haskey(rows, k) || continue
        (p, form) = rows[k]
        if form === :ctor
            hit = String[r for r in refs if r in explicit && _structor_marker(r, ("C1", "C2"); follow = ('E', 'I')) !== nothing]
            names = String[]
            for h in hit
                r = _structor_marker(h, ("C1", "C2"); follow = ('E', 'I'))
                append!(names, filter(in(explicit), [h[1:first(r)] * v * h[last(r)+1:end] for v in ("1", "2")]))
            end
            out[k] = (unique!(names), isempty(names) ? "is a constructor template's instance no C++ code can call: " *
                      "an object made from exactly those arguments is made by another constructor of the class" : "")
            continue
        end
        (scope, fname) = _split_qualified(p.name)
        written = scope === nothing || isempty(scope) ? String[] : String.(split(scope, "::"; keepempty = false))
        mine = demangle(sym)
        wanted = mine === nothing ? nothing : parameters(_without_abi_tags(String(mine)))
        names = String[]
        other = ""
        for r in refs
            dm = demangle(r)
            dm === nothing && continue
            d = _without_abi_tags(String(dm))
            parts = _qualified_name_parts(d)
            (isempty(parts) || bare(parts[end]) != bare(fname)) && continue
            if within(written, parts[1:end-1]) && parameters(d) == wanted
                push!(names, r)
            else
                other = String(dm)
            end
        end
        out[k] = (names, !isempty(names) ? "" : isempty(other) ?
                  "is inlined into every caller (always_inline), so the library has no function for it" :
                  "no function of that name takes exactly ($(p.params)): a call with arguments of exactly those types reaches `$other`")
    end
    return out
end

"""
    _next_form(p, form, why, kind) -> Union{Nothing,Symbol}

How a row the compiler refused is named next, or `nothing` when there is no
other way: `form` is how it was named (`nothing`: by its address), `why` the
compiler's error, `kind` whether its scope is a class (`:member`) or not
(`:free`). An address that deduces no return type is named through a call
(`_pick_definition`), a constructor by its explicit instantiation (that it is
one is the compiler's answer: a namespace may hold a function of its own
name, and an entry may name the class by an alias), and a free function no address names by a use, which is what finds a friend
defined in its class.
"""
function _next_form(p, form::Union{Nothing,Symbol}, why::AbstractString, kind::Symbol)::Union{Nothing,Symbol}
    p.params === nothing && return nothing
    if form === nothing
        # One written with template arguments has no such spelling (`_instance_row_error`).
        _is_constructor_error(why) && return (p.isconst || !isempty(p.ref) || endswith(p.name, ">")) ? nothing : :ctor
        _address_deduction_failed(why) && return kind
    elseif form !== :free
        return nothing
    end
    return kind === :free && !p.isconst && isempty(p.ref) ? :friend : nothing
end

"Does clang's error say the name whose address a row takes is a constructor?"
_is_constructor_error(e::AbstractString) = occursin("constructor name", e) || occursin("address of a constructor", e)

"""
    _instance_row_error(entry, p, err; note = nothing) -> String

What to tell the recipe's author about an entry the compiler refused, from
its error (`err`): what is wrong and, where it is the usual case, what to
add. For a row named through a call (`_pick_definition`), `note` is why that
call did not compile (`_pick_notes`).
"""
function _instance_row_error(entry::AbstractString, p, err::AbstractString;
                             note::Union{Nothing,AbstractString} = nothing)::String
    e = String(err)
    picked = occursin(r"no matching function for call to 'pick_instance_\d+'", e)
    if !picked && (occursin("<overloaded function type>", e) || occursin("is ambiguous", e) ||
                   occursin("address of overloaded function", e))
        return p.params === nothing ?
            "names more than one overload: add the parameter list of the one meant, as C++ declares it " *
            "(`$(p.name)(…)`, with `const` after it for a const member function)" :
            "more than one overload takes exactly ($(p.params))$(p.isconst ? " const" : "")$(p.ref): spell the template arguments out"
    elseif p.params !== nothing && (picked || occursin(r"no matching function for call to '(m|mc|mr|mcr)'", e))
        # A named function of the set takes exactly these parameters when a
        # call with arguments of exactly their types reaches it: the note
        # says why that call did not compile.
        return "no overload of `$(p.name)` takes exactly ($(p.params))$(p.isconst ? " const" : "")$(p.ref)" *
               (picked && note !== nothing ? " (a call with arguments of exactly those types: $(note))" : "") *
               (p.isconst ? "" : "; a const member function is written with `const` after its parameter list") *
               (isempty(p.ref) ? ", one declared with `&` or `&&` with that after it" : "") *
               ", and the parameter types are spelled as declared (`const double&`, not `double`)"
    elseif _is_constructor_error(e) && p.params !== nothing && endswith(p.name, ">")
        (scope, last) = _split_qualified(p.name)
        return "C++ has no way to write a constructor's template arguments, and the compiler deduces them: " *
               "write the parameter list alone (`$(scope)::$(first(split(last, '<')))($(p.params))`)"
    elseif _is_constructor_error(e) || (occursin("explicit instantiation", e) && occursin("not an instantiation", e))
        return "is a constructor" * (p.params === nothing ? ", and an entry names a constructor template's instance " *
               "by its parameter list (`$(p.name)(…)`, every parameter as declared)" : " that is no template") *
               ": the build defines a class's other inline constructors itself " *
               "once the class is in the debug info ([types] records makes a class no source uses visible)"
    elseif occursin("explicit instantiation", e) || occursin("no matching constructor", e)
        return "no constructor template of the class takes exactly ($(p.params)): every parameter is written as " *
               "declared, one with a default value too, with the template arguments put in ($e)"
    elseif occursin("address of a destructor", e)
        return "is a destructor, which has no address"
    end
    return "does not compile: $e"
end

"""
    generate_instantiated_functions(config, cpp_files) -> cpp_files

Write the `[types] instantiate` unit under the build cache, append it to
`cpp_files`, and write beside it the symbols its rows define, for the link
(`_instantiated_symbols`). Every way an entry can fail is a build error that
names it: the entry does not parse, the include block does not compile (each
header is then checked alone and named), an entry does not compile or names
several overloads (`_instance_row_error`), its member is virtual, its
function has no body in the headers, or the headers define a function with
external linkage. Nothing listed returns `cpp_files` as given and removes a
stale unit and sidecar.
"""
function generate_instantiated_functions(config::RepliBuildConfig, cpp_files::Vector{String})::Vector{String}
    unit_path = _instantiate_unit_path(config)
    symbols_path = _instantiate_symbols_path(config)
    entries = unique(String[String(strip(e)) for e in config.types.instantiate])
    entries_path = _instantiate_entries_path(config)
    if isempty(entries)
        rm(unit_path; force = true)
        rm(symbols_path; force = true)
        rm(entries_path; force = true)
        return cpp_files
    end
    config.wrap.language == :cpp ||
        error("$(_types_table(config)) instantiate names C++ functions, and this project's [wrap] language is " *
              "$(repr(string(config.wrap.language))).")
    rm(symbols_path; force = true)
    rm(entries_path; force = true)
    cache_dir = get_cache_path(config)
    mkpath(cache_dir)
    headers = unique(vcat(String[String(h) for h in config.wrap.shim_headers],
                          String[String(h) for h in config.types.template_headers]))
    header_list = isempty(headers) ? "none listed" : join(headers, ", ")
    fail(lines) = error("$(_types_table(config)) instantiate: $(length(lines)) entr$(length(lines) == 1 ? "y" : "ies") " *
                        "cannot be emitted:\n" * join(lines, "\n") *
                        "\nAn entry is a function as C++ spells it (`ns::f<double>`, `ns::C::g`), " *
                        "with its parameter list where the name is several overloads (`ns::f<double>(double)`), " *
                        "declared in the headers of $(_type_header_keys(config)) ($(header_list)).")

    parsed = Any[]
    bad = String[]
    for e in entries
        p = _parse_instance_entry(e)
        p isa String ? push!(bad, "  $e: $p") : push!(parsed, (e, p))
    end
    isempty(bad) || fail(bad)

    probe = joinpath(cache_dir, "replibuild_instantiate_probe.cpp")
    probe_ir = joinpath(cache_dir, "replibuild_instantiate_probe.ll")
    first_error(out) = (lines = split(out, '\n'); k = findfirst(l -> occursin("error", l), lines);
                        k === nothing ? String(strip(first(out, 200))) : String(strip(lines[k])))
    cleanup() = (rm(probe; force = true); rm(probe_ir; force = true))

    # The include block alone first: a header that does not compile puts its
    # errors on the lines of entries that are fine.
    (inc_ok, inc_out) = _unit_probe(config, probe, _instantiate_unit_text(headers, Any[]))
    if !inc_ok
        hbad = String[]
        for (i, h) in enumerate(headers)
            p = joinpath(cache_dir, "replibuild_instantiate_probe_h$(i).cpp")
            (hok, hout) = _unit_probe(config, p, _instantiate_unit_text([h], Any[]))
            rm(p; force = true)
            hok || push!(hbad, "  $h: $(first_error(hout))")
        end
        cleanup()
        error("$(_types_table(config)) instantiate: the headers the unit includes (" *
              (config.graph === nothing ? "[wrap] shim_headers, then [types] template_headers" : _type_header_keys(config)) *
              ") do not compile" *
              (isempty(hbad) ? " together: $(first_error(inc_out))" : ":\n" * join(hbad, "\n")))
    end

    function traced(out, text)
        rows = _instance_row_of_line(text)
        named = Dict{Int,String}()
        notes = Dict{Int,String}()
        for (line, why) in _unit_bad_lines(out, probe)
            r = get(rows, line, nothing)
            r === nothing || get!(named, r, why)
        end
        for (line, why) in _pick_notes(out, probe)
            r = get(rows, line, nothing)
            r === nothing || (notes[r] = why)
        end
        return (named, notes)
    end
    # A row the compiler refuses is named again the next way there is
    # (`_next_form`): an address that deduces no return type, because its
    # overload set also holds a function template, through a call
    # (`_pick_definition`), on an object where the name's scope is a type,
    # else as a free function (`_instance_kinds`); a constructor by its
    # explicit instantiation; a free function no address names by a use, which
    # finds a friend defined in its class. A row that compiled as first
    # written is written the same way.
    picks = Dict{Int,Symbol}()
    kinds = Dict{Int,Symbol}()
    said = Dict{Int,Tuple{String,Union{Nothing,String}}}()   # why a row was not nameable before its use was tried
    text = _instantiate_unit_text(headers, parsed; picks = picks, probe = true)
    (ok, out) = _unit_probe(config, probe, text)
    for _ in 1:3
        ok && break
        (named, notes) = traced(out, text)
        retry = Dict{Int,Any}(r => parsed[r + 1][2] for r in keys(named)
                              if parsed[r + 1][2].params !== nothing && get(picks, r, :free) === :free && !haskey(kinds, r))
        isempty(retry) || merge!(kinds, _instance_kinds(config, cache_dir, headers, retry))
        moved = false
        for (r, why) in named
            form = _next_form(parsed[r + 1][2], get(picks, r, nothing), why, get(kinds, r, :member))
            form === nothing && continue
            form === :friend && (said[r] = (why, get(notes, r, nothing)))
            picks[r] = form
            moved = true
        end
        moved || break
        text = _instantiate_unit_text(headers, parsed; picks = picks, probe = true)
        (ok, out) = _unit_probe(config, probe, text)
    end
    if !ok
        (named, notes) = traced(out, text)
        # No use found a friend either: what the compiler said of the name.
        for (r, (why, note)) in said
            haskey(named, r) || continue
            named[r] = why
            note === nothing ? delete!(notes, r) : (notes[r] = note)
        end
        cleanup()
        isempty(named) && error("$(_types_table(config)) instantiate: the generated unit does not compile: $(first_error(out))")
        fail(String["  $(parsed[r + 1][1]): $(_instance_row_error(parsed[r + 1][1], parsed[r + 1][2], named[r];
                                                                  note = get(notes, r, nothing)))"
                    for r in sort!(collect(keys(named)))])
    end

    # What each row names, from the unit's IR.
    (irok, irout) = _unit_probe(config, probe, text; ir = probe_ir)
    if !(irok && isfile(probe_ir))
        cleanup()
        error("$(_types_table(config)) instantiate: the generated unit did not compile to IR: $(first_error(irout))")
    end
    held = _instance_symbols(probe_ir)
    (defined, _) = _ir_defined_declared(probe_ir)
    foreign = _strong_definitions(probe_ir)
    used = _use_row_symbols(probe_ir, Dict{Int,Any}(r => (parsed[r + 1][2], how) for (r, how) in picks if how === :friend))
    ctors = Dict{Int,Any}(r => (parsed[r + 1][2], how) for (r, how) in picks if how === :ctor)
    if !isempty(ctors)
        (cok, cout) = _unit_probe(config, probe, text; ir = probe_ir, extra = ["-Xclang", "-disable-llvm-passes"])
        cok || (cleanup(); error("$(_types_table(config)) instantiate: the generated unit did not compile to IR: $(first_error(cout))"))
        named = _use_row_symbols(probe_ir, ctors)
        # Definitions all, the complete-object one often as an alias of the
        # base-object one, which `_ir_defined_declared` does not list.
        foreach(((names, _),) -> union!(defined, names), values(named))
        merge!(used, named)
    end
    cleanup()
    if !isempty(foreign)
        error("$(_types_table(config)) instantiate: the headers the unit includes define $(length(foreign)) function(s) or " *
              "variable(s) with external linkage ($(_demangle(first(foreign)))$(length(foreign) > 1 ? ", …" : "")). " *
              "Such a header is an implementation file for one translation unit: " *
              (config.graph === nothing ?
               "list it in [compile] header_sources, which compiles it once by itself, and leave it out of " :
               "leave it out of ") * _type_header_keys(config) * ".")
    end
    symbols = String[]
    of_entry = Dict{String,Vector{String}}()
    bad = String[]
    for (k, (e, p)) in enumerate(parsed)
        (names, why) = get(used, k - 1, (get(held, k - 1, String[]), ""))
        if !isempty(why)
            push!(bad, "  $e: $why")
        elseif isempty(names)
            push!(bad, "  $e: is a virtual member function, which has no address of its own: " *
                       "its definition comes with its class's virtual table")
        elseif !any(in(defined), names)
            push!(bad, "  $e: has no body in the headers ($(_demangle(first(names)))): the library's own " *
                       "sources define it or nothing does, and an entry names a function template's " *
                       "specialization or an inline function")
        else
            append!(symbols, filter(in(defined), names))
            of_entry[e] = sort!(unique!(filter(in(defined), names)))
        end
    end
    isempty(bad) || fail(bad)

    _write_if_changed(unit_path, _instantiate_unit_text(headers, parsed; picks = picks))
    sort!(unique!(symbols))
    open(symbols_path, "w") do io
        JSON.print(io, symbols)
    end
    open(entries_path, "w") do io
        JSON.print(io, of_entry)
    end
    # A constructor is one function under two symbols.
    println("  instantiate: $(length(unique(values(of_entry)))) function(s) $(_types_table(config)) instantiate names, compiled from the headers")
    return vcat(cpp_files, [unit_path])
end

"""
    _instantiated_entries(config) -> Dict{String,Vector{String}}

Each `[types] instantiate` entry of the current build with the symbols its
row defines, or none.
"""
function _instantiated_entries(config::RepliBuildConfig)::Dict{String,Vector{String}}
    path = _instantiate_entries_path(config)
    isfile(path) || return Dict{String,Vector{String}}()
    d = try
        _read_json(path)
    catch
        return Dict{String,Vector{String}}()
    end
    d isa AbstractDict || return Dict{String,Vector{String}}()
    return Dict{String,Vector{String}}(String(k) => String[String(x) for x in v]
                                       for (k, v) in d if v isa AbstractVector)
end

"""
    _unbound_instances(entries, functions) -> Vector{Tuple{String,String}}

The `[types] instantiate` entries (entry => its symbols) none of whose
symbols the metadata's `functions` describe so that a wrapper can call it,
each with the reason: no row (a screen between the symbol table and the
metadata left it out, or the library does not export it), or a row with no
debug information (the wrapper refuses a call it would have to guess).
"""
function _unbound_instances(entries::AbstractDict, functions::AbstractVector)::Vector{Tuple{String,String}}
    rows = Dict{String,Any}()
    for f in functions
        f isa AbstractDict && (rows[String(get(f, "mangled", ""))] = f)
    end
    out = Tuple{String,String}[]
    for e in sort!(collect(keys(entries)))
        syms = String[String(s) for s in entries[e]]
        found = [rows[s] for s in syms if haskey(rows, s)]
        if isempty(found)
            push!(out, (e, "the build compiled $(join(syms, ", ")) and the metadata has no function for it: " *
                           "the library's symbol table does not offer it to the wrapper"))
        elseif all(f -> get(f, "return_type_source", "dwarf") == "inferred", found)
            push!(out, (e, "no debug information describes $(join(syms, ", ")), and the wrapper refuses to " *
                           "call a function whose signature it would have to guess"))
        end
    end
    return out
end

"Say, by entry, which `[types] instantiate` functions the build compiled and the metadata cannot offer to a wrapper."
function _report_unbound_instances(config::RepliBuildConfig, metadata_path::AbstractString)
    (isempty(config.types.instantiate) || config.wrap.language != :cpp) && return Tuple{String,String}[]
    entries = _instantiated_entries(config)
    isempty(entries) && return Tuple{String,String}[]
    unbound = _unbound_instances(entries, get(_read_json(metadata_path), "functions", Any[]))
    isempty(unbound) || @warn "$(_types_table(config)) instantiate: $(length(unbound)) entr$(length(unbound) == 1 ? "y is" : "ies are") " *
                              "compiled into the library and cannot be wrapped:\n" *
                              join(("  $e: $why" for (e, why) in unbound), "\n")
    return unbound
end

"The symbols the current build's `[types] instantiate` unit defines, or none."
function _instantiated_symbols(config::RepliBuildConfig)::Set{String}
    path = _instantiate_symbols_path(config)
    isfile(path) || return Set{String}()
    names = try
        _read_json(path)
    catch
        return Set{String}()
    end
    return names isa AbstractVector ? Set{String}(String(n) for n in names) : Set{String}()
end

# =============================================================================
# HEADERS COMPILED AS A UNIT OF THEIR OWN (`[compile] header_sources`)
# -----------------------------------------------------------------------------
# Some headers DEFINE functions with external linkage and are meant to be
# compiled by exactly one translation unit: an implementation file in header
# form. Clipper2's `clipper.export.h` is its C API (`BooleanOp64`,
# `InflatePaths64`, `Version`, `DisposeArray64`), defined in the header and
# included by none of the library's own sources; the Hub compiled a
# two-line file of its own (`src/export_tu.cpp`) to get it into the library.
# `[compile] header_sources` lists such headers, in include order, and the
# build writes that file: one generated source (`replibuild_header_sources.c`
# or `.cpp`, by `[wrap] language`) that includes them, compiled with the
# project's flags beside the library's own sources.
#
# Compiled exactly once. Every other generated unit includes headers too (the
# forced unit, the ownership unit, the macro-shim, templates, records and
# instantiate units), and one that included such a header defined each of
# its functions a second time: the link failed with "multiple definition of"
# (fmt and clipper2 on the 4.6.0 release sweep), and `drop_defining_headers!`
# is the repair that finds such a header after the fact. A header source is
# known up front instead: `[wrap] shim_headers` and `[types]
# template_headers` may not list one (`ConfigurationManager._check_header_sources`
# at load, `_header_source_overlap` here by resolved path), and the forced and
# ownership units leave it out of every row's include list
# (`_is_header_source`).
#
# A header that does not compile is a build error naming the entry: the
# entries are compiled as prefixes, and the first prefix that fails names
# the header that broke it (a header that needs another listed before it
# fails on its own line). Graph mode refuses the key at load: a graph's
# libraries are what the project's own build system compiles.
# =============================================================================

"The generated unit `[compile] header_sources` compiles: one source including the listed headers, in order."
_header_sources_path(config::RepliBuildConfig) =
    joinpath(get_cache_path(config), "replibuild_header_sources.$(config.wrap.language == :c ? "c" : "cpp")")

"""
    _header_sources_text(headers) -> String

The unit: a comment and one `#include` per header, in the order given (a
name in `<…>` or quotes as is, anything else quoted).
"""
function _header_sources_text(headers::AbstractVector)::String
    io = IOBuffer()
    println(io, "// Auto-generated by RepliBuild: [compile] header_sources, headers that define functions, compiled once as a unit of their own")
    for h in headers
        hs = String(h)
        println(io, (startswith(hs, "<") || startswith(hs, "\"")) ? "#include $hs" : "#include \"$hs\"")
    end
    return String(take!(io))
end

"An include spelling with its `<…>` or quotes taken off."
_bare_include(h::AbstractString) = String(strip(String(h), ['<', '>', '"', ' ']))

"""
    _resolve_include(config, h) -> Union{String,Nothing}

The file the include spelling `h` names: itself when absolute, else the
first `[compile] include_dirs` entry holding it, as a canonical real path
(`_canon_path`). `nothing` when no include folder has it.
"""
function _resolve_include(config::RepliBuildConfig, h::AbstractString)
    b = _bare_include(h)
    cands = isabspath(b) ? [b] : [joinpath(d, b) for d in get_include_dirs(config)]
    for c in cands
        isfile(c) && return _canon_path(realpath(c))
    end
    return nothing
end

"The real paths of the `[compile] header_sources` an include folder resolves."
function _header_source_paths(config::RepliBuildConfig)::Set{String}
    out = Set{String}()
    for h in config.compile.header_sources
        p = _resolve_include(config, h)
        p === nothing || push!(out, p)
    end
    return out
end

"""
    _is_header_source(units, h) -> Bool

Whether the header `h` (an absolute path, as a record's `decl_files` give
it, or an include spelling) is one of `units` (`_header_source_paths`).
"""
function _is_header_source(units::AbstractSet{String}, h::AbstractString)::Bool
    isempty(units) && return false
    b = _bare_include(h)
    isabspath(b) && isfile(b) || return false
    return _canon_path(realpath(b)) in units
end

"""
    _header_source_overlap(config) -> Vector{String}

The `[wrap] shim_headers` and `[types] template_headers` entries that
resolve to a `[compile] header_sources` file under another spelling (the same
spelling is refused at load).
"""
function _header_source_overlap(config::RepliBuildConfig)::Vector{String}
    units = _header_source_paths(config)
    isempty(units) && return String[]
    out = String[]
    for h in vcat(config.wrap.shim_headers, config.types.template_headers)
        p = _resolve_include(config, h)
        (p !== nothing && p in units) && push!(out, String(h))
    end
    return out
end

"""
    _header_sources_probe(config, path, text) -> (ok, output)

`text`, written to `path`, compiled `-fsyntax-only` the way the build will
compile the unit: the C bucket's compiler and no C++ standard flag for a C
project, `clang++` otherwise, the project's flags, include folders and
defines.
"""
function _header_sources_probe(config::RepliBuildConfig, path::String, text::String)
    write(path, text)
    lang = config.wrap.language == :c ? :c : :cpp
    probe = _probe_compiler(lang)
    flags = get_compile_flags(config)
    lang === :c && (flags = filter(f -> !startswith(f, "-std=c++") && !startswith(f, "-std=gnu++"), flags))
    incs  = include_args(config)
    defs  = ["-D$(k)=$(v)" for (k, v) in config.compile.defines]
    errbuf = IOBuffer()
    try
        p = run(pipeline(ignorestatus(`$probe -fsyntax-only $flags $incs $defs $path`),
                         stdout = devnull, stderr = errbuf))
        return (p.exitcode == 0, String(take!(errbuf)))
    catch e
        return (false, "probe compiler unavailable: $e")
    end
end

"""
    generate_header_sources(config, cpp_files) -> cpp_files

Write the `[compile] header_sources` unit under the build cache and append it
to `cpp_files`. A header `[wrap] shim_headers` or `[types] template_headers`
also names under another spelling is a build error (the same spelling is one
at load), and so is a header that does not compile: the entries are compiled
as prefixes and the first that fails is named with the compiler's first
error. Nothing listed returns `cpp_files` as given and removes a stale unit.
"""
function generate_header_sources(config::RepliBuildConfig, cpp_files::Vector{String})::Vector{String}
    cache_dir = get_cache_path(config)
    path = _header_sources_path(config)
    for ext in ("c", "cpp")
        p = joinpath(cache_dir, "replibuild_header_sources.$ext")
        p == path || rm(p; force = true)
    end
    headers = unique(String[String(strip(h)) for h in config.compile.header_sources])
    if isempty(headers)
        rm(path; force = true)
        return cpp_files
    end
    mkpath(cache_dir)
    both = _header_source_overlap(config)
    isempty(both) ||
        error("[compile] header_sources: $(join(both, ", ")) is also included by every generated unit " *
              "([wrap] shim_headers or [types] template_headers) under another spelling. A header source " *
              "defines its functions and is compiled once, by itself: list it in one place only.")
    probe = joinpath(cache_dir, "replibuild_header_sources_probe.$(config.wrap.language == :c ? "c" : "cpp")")
    first_error(out) = (lines = split(out, '\n'); k = findfirst(l -> occursin("error", l), lines);
                        k === nothing ? String(strip(first(out, 200))) : String(strip(lines[k])))
    text = _header_sources_text(headers)
    (ok, out) = _header_sources_probe(config, probe, text)
    if !ok
        for k in eachindex(headers)
            (pok, pout) = _header_sources_probe(config, probe, _header_sources_text(headers[1:k]))
            pok && continue
            rm(probe; force = true)
            error("[compile] header_sources: `$(headers[k])` does not compile" *
                  (k == 1 ? "" : " after $(join(("`$h`" for h in headers[1:k-1]), ", "))") *
                  ": $(first_error(pout))\nThe headers are included in the order listed, with " *
                  "[compile]'s flags and include folders: list first a header that declares what " *
                  "a later one uses.")
        end
        rm(probe; force = true)
        error("[compile] header_sources: the unit does not compile: $(first_error(out))")
    end
    rm(probe; force = true)
    _write_if_changed(path, text)
    println("  header sources: $(length(headers)) header(s) compiled once, as a unit of their own")
    return vcat(cpp_files, [path])
end
