# Wrapper/Utils/Traps.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# Refusals: the bodies and messages of the trap stubs.

"""
    _x87_crossings(func) -> Vector{String}

What `func` passes or returns BY VALUE as `long double` (x86-64: the 80-bit x87
type, in a 16-byte slot), one phrase each; empty when nothing does.

There is no Julia type for it and no `ccall` shape. A return comes back in the
x87 register `ST0`, where `ccall` never looks: the return mapper's
`NTuple{2, UInt64}` read RAX:RDX and handed back garbage that looked like data
(F5b). A parameter is X87 class, passed in memory; the parameter mapper's `Any`
was refused only by making the whole wrapper refuse to write. Both generators
turn such a function into a trap, so it is loud and the rest of the module
loads. A `long double*` is an ordinary pointer and is not reported.
"""
function _x87_crossings(func)
    norm(t) = strip(replace(String(t), r"^(?:(?:const|volatile)\s+)+" => "",
                                       r"(?:\s+(?:const|volatile))+$" => ""))
    out = String[]
    for p in get(func, "parameters", [])
        norm(get(p, "c_type", "")) == "long double" &&
            push!(out, "takes `long double` $(get(p, "name", "")) by value")
    end
    norm(get(get(func, "return_type", Dict()), "c_type", "")) == "long double" &&
        push!(out, "returns `long double`")
    return out
end

"""
    _x87_trap_body(julia_name, crossings) -> String

The body of the trap `_x87_crossings` calls for, shared by both generators.
"""
_x87_trap_body(julia_name::AbstractString, crossings::Vector{String}) =
    "    Base.error(" * repr(
        "ABI Safety Trap: cannot call '$julia_name'. It $(join(crossings, " and ")). " *
        "`long double` is the 80-bit x87 type: Julia has no equivalent, and ccall " *
        "cannot return it (x87 register ST0) or pass it (x87 memory class). Keep it " *
        "out with [wrap] exclude_symbols, or wrap a `double`-typed shim.") * ")\n"

# Why a by-value crossing of a name several types share is refused: the text
# after the `FunctionGen.conflict_crossings` phrases in every generator's stub.
# Types of one name in different scopes are told apart by their scopes
# (`Compiler._scope_shared_names!`); what is left shares the scope too, or its
# scope is not known (C gives each file its own `struct state`; a class local
# to a function).
const _CONFLICT_TRAP_NOTE =
    "Those types share their name and their scope, or their scope is not known " *
    "(C gives each file its own `struct state`), so RepliBuild keeps one definition " *
    "for the name, which need not be the one this function means, and no call could " *
    "pass it correctly. Keep the function out with [wrap] exclude_symbols."

"""
    _conflict_trap_body(julia_name, crossings) -> String

The body of the trap `FunctionGen.conflict_crossings` calls for on the ccall
paths: GeneratorC's, and the varargs path of both generators. GeneratorCpp's
thunk path raises the same text from `thunk_crossings`.
"""
_conflict_trap_body(julia_name::AbstractString, crossings::Vector{String}) =
    "    Base.error(" * repr(
        "ABI Safety Trap: cannot call '$julia_name'. It $(join(crossings, "; ")). " *
        _CONFLICT_TRAP_NOTE) * ")\n"

"""
    _unresolved_return_trap_msg(julia_name, demangled, c_ret) -> String

The refusal GeneratorCpp's Tier 2 path raises for a function whose return the
Julia side could not type: `thunk_crossings` accepted the crossing, but the
metadata's `julia_type` is the `Any` sentinel and no struct, enum or STL
lookup resolved the C spelling. `JITManager.invoke` refuses `Any` at the call
("unresolved `Any` sentinel"), so such a function was uncallable; the stub says
so where it is defined, like every other ABI trap, and no thunk is compiled
for it. Boost.JSON's `key_value_pair::key()` reached `invoke` this way until
the lookup read the cv-stripped spelling (2026-11-01).
"""
function _unresolved_return_trap_msg(julia_name::AbstractString, demangled::AbstractString,
                                     c_ret::AbstractString)::String
    return "ABI Safety Trap: cannot call '$julia_name' ($demangled). It returns `$c_ret`, and no " *
           "Julia type was resolved for that return: the metadata maps it to nothing this wrapper " *
           "emits, so the thunk's result could not be read. A type only declared here (header-only, " *
           "constructor homing) is recovered by building with `-Xclang -fno-use-ctor-homing` or " *
           "`-fstandalone-debug` in [compile] flags; otherwise keep the function out with " *
           "[wrap] exclude_symbols."
end

"""
    _thunk_trap_msg(julia_name, demangled, crossings) -> String

The refusal GeneratorCpp's Tier 2 path raises for a function
`FunctionGen.thunk_crossings` refuses, each cause explained as itself, in this
order: a `long double` or binary128 scalar by value (`scalar_trap`: Julia has
no type for it and no call path carries it, so the way around is a shim through
`double` or a pointer), a record whose layout is missing from DWARF
(`layout_trap`, which a build flag can recover), a record that is defined there
and that the build could not lay out (`unlaid_trap`: which part stopped it, and
no flag, since none changes it), the convention's own refusal
of a record it has the layout of (`abi_trap`), and a name several types share
(`conflict_trap`). The scalar used to be explained as a record whose layout is
missing, with the advice to build with `-fstandalone-debug`, which cannot
change a scalar (imath's `Math<long double>::sqrt`, 2026-12-12).
"""
function _thunk_trap_msg(julia_name::AbstractString, demangled::AbstractString, crossings)::String
    msg = "ABI Safety Trap: cannot call '$julia_name' ($demangled)."
    if crossings.scalar_trap !== nothing
        msg *= " It $(crossings.scalar_trap). " *
               uppercasefirst(JLCSIRGenerator.FunctionGen.unheld_float_note(crossings.scalar_types)) *
               ", so no call could pass it. " * _UNHELD_FLOAT_ADVICE
    end
    if crossings.layout_trap !== nothing
        msg *= " It $(crossings.layout_trap), and that record's layout is not in this " *
               "library's DWARF, so no call could pass it correctly. A type " *
               "only declared here (header-only, constructor homing) is " *
               "recovered by building with `-Xclang -fno-use-ctor-homing` or " *
               "`-fstandalone-debug` in [compile] flags; otherwise keep the " *
               "function out with [wrap] exclude_symbols."
    end
    if crossings.unlaid_trap !== nothing
        msg *= " It $(crossings.unlaid_trap). The record is defined in this library's DWARF, and " *
               "RepliBuild cannot assemble its layout from that, so no call could pass it correctly. " *
               "Keep the function out with [wrap] exclude_symbols, or wrap a shim that takes the " *
               "record by pointer."
    end
    # The convention's own refusal: the record's layout is known, and SysV
    # still has no register the thunk could read it from, or its class cannot
    # be told from DWARF.
    if crossings.abi_trap !== nothing
        msg *= " It $(crossings.abi_trap), so no thunk could call it. Keep the " *
               "function out with [wrap] exclude_symbols, or wrap a shim that takes " *
               "the record by pointer or returns a `double`."
    end
    if crossings.conflict_trap !== nothing
        msg *= " It $(crossings.conflict_trap). " * _CONFLICT_TRAP_NOTE
    end
    return msg
end

# What a caller of a function refused for a `long double` by value can do:
# docs/src/calling.md, "long double".
const _UNHELD_FLOAT_ADVICE =
    "Keep the function out with [wrap] exclude_symbols, or wrap a shim that takes and returns " *
    "`double` (a [wrap.macros] entry of the same name) or passes the value by pointer."

# The reason a `long double` or binary128 refusal gives, as a clause after
# "it": the positions, then why (`_refused_doc`'s `why`).
_unheld_float_reason(crossings) =
    "$(crossings.scalar_trap). " * uppercasefirst(JLCSIRGenerator.FunctionGen.unheld_float_note(crossings.scalar_types))
_x87_reason(x87::Vector{String}) =
    join(x87, " and ") * ". " * uppercasefirst(JLCSIRGenerator.FunctionGen.unheld_float_note(["long double"]))

"""
    _refused_doc(doc, why) -> String

The docstring `doc` of a function the wrapper defines only to refuse, made to
say so: its signature line loses the `-> T` it would return, and its
`# Returns` section becomes `# Refused`, saying the call raises an
`ABI Safety Trap` because it `why`. Before, a `long double` stub's docstring
advertised the `NTuple{2, UInt64}` the type map spells the return as, while
the function raised. `doc` empty (no docs generated) stays empty.
"""
function _refused_doc(doc::AbstractString, why::AbstractString)::String
    isempty(doc) && return String(doc)
    # The text lands inside a docstring literal: no interpolation, no escapes.
    why = replace(String(why), "\\" => "\\\\", "\$" => "\\\$")
    d = replace(String(doc), r"^(    [^\n]*?) -> [^\n]*$"m => s"\1"; count = 1)
    return replace(d, r"# Returns\n- `[^\n]*`" =>
                       "# Refused\nCalling it raises an `ABI Safety Trap`: it $why."; count = 1)
end

"""
    _report_unheld_floats(refused, final_text)

The `wrap:` line for the functions refused because they cross a `long double`
or binary128 scalar by value (`refused`: Julia name => the types), counted over
the functions `final_text` still defines. Nothing when there are none.
"""
function _report_unheld_floats(refused::AbstractDict, final_text::AbstractString)
    names = sort!([String(n) for n in keys(refused) if occursin("\nfunction $(n)(", final_text)])
    isempty(names) && return nothing
    types = sort!(unique(vcat((refused[n] for n in names)...)))
    println("  wrap: $(length(names)) function(s) take or return ", join(("`$t`" for t in types), " or "),
            " by value and are refusals (", JLCSIRGenerator.FunctionGen.unheld_float_note(types),
            "; a shim taking `double` or a pointer can be wrapped instead): ",
            join(first(names, 8), ", "), length(names) > 8 ? ", …" : "")
    return nothing
end
