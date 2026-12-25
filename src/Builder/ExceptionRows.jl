# ExceptionRows.jl - part of `module OwnershipUnit`, included by
# Builder/OwnershipUnit.jl.
#
# The ownership unit's rows for exception classes: which classes of a library
# may be thrown, and the function the build compiles for each, which sees a
# kept exception as that class (`replibuild_own_excas_<n>`).
# `RepliBuild.CxxExceptions` is the Julia side.
#
# A class is nominated by what a compile knows of it, never by its name:
#
#   * it derives, by the DWARF's base classes, from a class of `std` (the
#     compiler then says whether that makes it a `std::exception`);
#   * the library's own code throws it: the linked IR names the class's type
#     information at every `__cxa_throw`;
#   * it is a base of a class thrown so, which a `catch` may name.

"The C++ a unit with an exception row adds after the preamble, and only such a unit, like `STRING_PREAMBLE`."
const EXC_PREAMBLE = raw"""
// ── An exception seen as a class (see ExceptionRows.jl) ─────────────────────
// `exc_as<T>(p)`: the T of the exception the std::exception_ptr at p holds, or
// null when it is none. The exception is thrown again and caught by reference:
// which class it is, and where that part is in the object, are the C++
// runtime's answers. The address stays the object's for as long as an
// exception_ptr holds it. `exc_facts<n, flags>` is instantiated so that its
// NAME states 1 (the unit can catch) and 2 (T is a std::exception).
#include <exception>

namespace replibuild_force {

#if defined(__cpp_exceptions) || defined(__EXCEPTIONS)
enum : unsigned long long { exc_catches = 1ull };
template <class T> const void* exc_as(const void* p) {
    try { std::rethrow_exception(*static_cast<const std::exception_ptr*>(p)); }
    catch (const T& e) { return __builtin_addressof(e); }
    catch (...) { return nullptr; }
}
#else
enum : unsigned long long { exc_catches = 0ull };
template <class T> const void* exc_as(const void*) { return nullptr; }
#endif

template <unsigned long long N, unsigned long long Flags> void exc_facts() {}

}  // namespace replibuild_force

#define RB_OWN_EXC_ROW(n, ...) \
    template void replibuild_force::own_facts<n, sizeof(replibuild_force::own<__VA_ARGS__>::V), \
                                              alignof(replibuild_force::own<__VA_ARGS__>::V), \
                                              replibuild_force::own<__VA_ARGS__>::flags>(); \
    template void replibuild_force::exc_facts<n, (unsigned long long)replibuild_force::exc_catches + \
                                              (std::is_base_of<std::exception, __VA_ARGS__>::value ? 2ull : 0ull)>(); \
    extern "C" { \
    RB_OWN_EXPORT const void* replibuild_own_excas_##n(const void* p) { return replibuild_force::exc_as<__VA_ARGS__>(p); } }
"""

const EXC_CATCHES = 0x01     # the unit was compiled with exceptions
const EXC_STD     = 0x02     # the row's class derives from `std::exception`

# An exception row's key, apart from the row the same class has when a
# function returns or takes it by value.
const EXC_KEY = "exception:"

const EXC_CANNOT_CATCH = "the library is compiled without exceptions"
# A class of the library derives from something of `std` that is no
# exception, and nothing throws it: it is no exception class, and nothing is
# said about it.
const NOT_AN_EXCEPTION = "it is no exception class: it derives from no std::exception, and the library throws none"

"""
    thrown_classes(ir_files; demangle) -> Set{String}

The types the code in `ir_files` throws, as C++ writes them: the type
information each `__cxa_throw` names.
"""
function thrown_classes(ir_files; demangle = Compiler._demangle)::Set{String}
    symbols = Set{String}()
    for f in ir_files
        isfile(f) || continue
        for line in eachline(f)
            occursin("@__cxa_throw(", line) || continue
            m = match(r"@__cxa_throw\([^@]*@(_ZTI[-a-zA-Z$._0-9]+|\"_ZTI[^\"]+\")", line)
            m === nothing || push!(symbols, String(strip(m.captures[1], '"')))
        end
    end
    out = Set{String}()
    for s in symbols
        dm = demangle(s)
        dm === nothing && continue
        startswith(dm, "typeinfo for ") && push!(out, String(dm[ncodeunits("typeinfo for ")+1:end]))
    end
    return out
end

# The library record a base class entry names, or `nothing` (a class of the
# standard library, one of another scope under the same bare name).
function _base_record(b::AbstractDict, structs)
    name = String(get(b, "type", ""))
    scope = get(b, "scope", nothing)
    if scope isa AbstractString && !isempty(scope)
        full = string(scope, "::", name)
        haskey(structs, full) && return full
    end
    def = get(structs, name, nothing)
    def isa AbstractDict || return nothing
    have = get(def, "scope", nothing)
    return (scope isa AbstractString && have isa AbstractString && scope != have) ? nothing : name
end

_of_std(b::AbstractDict) = (s = get(b, "scope", nothing); s isa AbstractString && (s == "std" || startswith(s, "std::")))

# `key` and every library record it derives from.
function _with_bases!(out::Set{String}, key::AbstractString, structs)
    key in out && return out
    push!(out, String(key))
    for b in get(structs[key], "base_classes", ())
        b isa AbstractDict || continue
        k = _base_record(b, structs)
        k === nothing || _with_bases!(out, k, structs)
    end
    return out
end

"""
    add_exceptions!(plan, classes, structs, record_abi; thrown, template_headers) -> plan

`plan` with one candidate row per class of `classes` (keys of `structs`) that
may be an exception: it derives from a class of `std`, or it is among `thrown`
(`thrown_classes`) or a base of one that is. Each is written by its own name
(`own_name`) with the headers that declare it. One no header declares or no
line can name is skipped with the reason.
"""
function add_exceptions!(plan::AbstractDict, classes, structs, record_abi; thrown = Set{String}(),
                         template_headers = String[])
    keys_ = sort!(String[String(k) for k in classes
                         if !startswith(String(k), "__enum__") && get(structs, k, nothing) isa AbstractDict &&
                            get(structs[k], "toolchain", false) != true])
    squeezed(t) = replace(String(t), " " => "")
    want = Set{String}(squeezed(t) for t in thrown)
    named = Dict{String,Any}(k => own_name(k, k, structs, record_abi) for k in keys_)
    is_thrown = Set{String}()
    for k in keys_
        named[k] !== nothing && squeezed(named[k][1]) in want && _with_bases!(is_thrown, k, structs)
    end
    skip!(k, why) = push!(plan["skipped"], Dict{String,Any}("key" => EXC_KEY * k, "reason" => why))
    for k in keys_
        from_std = any(d -> any(b -> b isa AbstractDict && _of_std(b) && _base_record(b, structs) === nothing,
                                get(structs[d], "base_classes", ())), _with_bases!(Set{String}(), k, structs))
        (from_std || k in is_thrown) || continue
        if named[k] === nothing
            skip!(k, "no line of C++ can name it (a type local to a file or a function, or a name two scopes share)")
            continue
        end
        headers = _record_headers(structs[k], template_headers)
        if isempty(headers)
            skip!(k, "no header declares it")
            continue
        end
        push!(plan["candidates"], Dict{String,Any}(
            "id" => length(plan["candidates"]), "key" => EXC_KEY * k, "class" => k, "exception" => true,
            "thrown" => k in is_thrown, "rank" => OWN_NAME_RANK, "expr" => named[k][1],
            "headers" => unique(vcat(headers, std_headers(named[k][1]))),
            "from" => k in is_thrown ? "the library throws it, or a class derived from it" : "derives from a class of std",
            "c_type" => k, "ret" => false, "bytes" => _dwarf_bytes(k, k, structs, record_abi)))
    end
    return plan
end

"What the compiled unit states per exception row id: `EXC_CATCHES`, `EXC_STD` (`exc_facts<n, flags>`)."
function exc_facts(ir_path::AbstractString)
    out = Dict{Int,Int}()
    isfile(ir_path) || return out
    for line in eachline(ir_path)
        startswith(line, "define ") || continue
        m = match(r"@\"?_ZN16replibuild_force9exc_factsIL[a-z](\d+)EL[a-z](\d+)EEEvv\"?\(", line)
        m === nothing || (out[parse(Int, m.captures[1])] = parse(Int, m.captures[2]))
    end
    return out
end

"Why the compiler's answer (`flags`) leaves an exception row out, or `nothing`; `std_exception` is recorded on it."
function _exception_refusal!(r::AbstractDict, flags::Integer)
    (flags & EXC_CATCHES) == 0 && return EXC_CANNOT_CATCH
    r["std_exception"] = (flags & EXC_STD) != 0
    return (r["std_exception"] || get(r, "thrown", false) == true) ? nothing : NOT_AN_EXCEPTION
end

"""
    exception_metadata(plan, structs) -> (exceptions, not_exceptions)

Per class with a row, `name` (as C++ writes it), `symbol`, the function that
sees an exception as it, and `std`, whether it is a `std::exception`; and per
class the build tried and could not serve, `name` and `reason`.
"""
function exception_metadata(plan::AbstractDict, structs)
    yes = Dict{String,Any}()
    no = Dict{String,Any}()
    for r in get(plan, "rows", Any[])
        (row_kind(r) === :exception && haskey(r, "flags")) || continue
        yes[String(r["class"])] = Dict{String,Any}("name" => String(r["expr"]), "symbol" => helper("excas", Int(r["id"])),
                                                   "std" => get(r, "std_exception", false) == true)
    end
    for s in get(plan, "skipped", Any[])
        key = String(s["key"])
        (startswith(key, EXC_KEY) && s["reason"] != NOT_AN_EXCEPTION) || continue
        class = key[ncodeunits(EXC_KEY)+1:end]
        haskey(yes, class) && continue
        scope = get(get(structs, class, Dict{String,Any}()), "scope", nothing)
        no[class] = Dict{String,Any}("name" => (scope isa AbstractString && !isempty(scope)) ? "$scope::$class" : class,
                                     "reason" => String(s["reason"]))
    end
    return (yes, no)
end
