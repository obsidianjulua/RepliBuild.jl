# Compiler/Demangle.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# Names: demangling (in-process, then `llvm-cxxfilt`), ABI tags and
# constructor/destructor markers in mangled names, and reading a demangled
# name (class, name, parameter list, operators).

const _CXA_DEMANGLE = Ref{Ptr{Cvoid}}(C_NULL)
const _CXA_DEMANGLE_LOOKED = Ref(false)

"`__cxa_demangle` from the C++ runtime Julia itself loads, or `C_NULL`. Looked up once."
function _cxa_demangle_ptr()
    _CXA_DEMANGLE_LOOKED[] && return _CXA_DEMANGLE[]
    _CXA_DEMANGLE_LOOKED[] = true
    for lib in ("libstdc++", "libstdc++-6", "libc++abi")
        h = Libdl.dlopen_e(lib)
        h == C_NULL && continue
        p = Libdl.dlsym_e(h, :__cxa_demangle)
        p == C_NULL && continue
        _CXA_DEMANGLE[] = p
        break
    end
    return _CXA_DEMANGLE[]
end

"""
    _cxa_demangle(symbol) -> Union{String,Nothing}

`symbol` read by the in-process demangler (`__cxa_demangle` of the C++ runtime
Julia loads), or `nothing`: no such runtime, or a name it refuses.
"""
function _cxa_demangle(symbol::AbstractString)::Union{String,Nothing}
    p = _cxa_demangle_ptr()
    p == C_NULL && return nothing
    status = Ref{Cint}(0)
    r = ccall(p, Ptr{UInt8}, (Cstring, Ptr{UInt8}, Ptr{Csize_t}, Ref{Cint}),
              String(symbol), C_NULL, C_NULL, status)
    r == C_NULL && return nothing
    s = status[] == 0 ? unsafe_string(r) : nothing
    # The buffer is the C++ runtime's `malloc`. On Linux that is the one
    # libc; on Windows Julia's `libstdc++-6.dll` and Julia share msvcrt,
    # but a few hundred bytes per build are cheaper than being wrong
    # about which CRT, so they are left to the process there.
    Sys.iswindows() || Libc.free(r)
    return s
end

"""
    _demangle(symbol; inprocess, fallback) -> Union{String,Nothing}

The Itanium demangling of `symbol`, or `nothing`. In process through the C++
runtime Julia loads (`__cxa_demangle`), which also reads clang's unified
`C4`/`D4` keys. A `C4` key demangles to the constructor as the compiler
spelled it, class and parameters fully qualified: `btRigidBody::
btRigidBodyConstructionInfo::btRigidBodyConstructionInfo(float, btMotionState*,
btCollisionShape*, btVector3 const&)`.

A name the in-process demangler refuses goes to `fallback`
(`_fallback_demangle_many`: the LLVM demangler, `llvm-cxxfilt`, its text
normalised to the in-process one's spelling, cached per process). That
runtime is older than the compiler: clang 17 and later mangle a non-type
template parameter of dependent type (the `enable_if` idiom) with `Tn`, which
libstdc++ answers "invalid name", and until 2026-12-12 this returned `nothing`
there and every reader fell back to the symbol (imath's `Vec3<T>::length`
was named `_ZNK9Imath_3_24Vec3IdE6lengthIdTnNSt9enable_ifI…`). Only a refused
name reaches the fallback, so no name the in-process demangler reads moves.

`inprocess` and `fallback` are seams for tests: `inprocess(sym)` answers a
string or `nothing`; `fallback(syms::Vector{String})` answers one string or
`nothing` per name. A caller with many symbols asks `_demangle_many`.
"""
function _demangle(symbol::AbstractString; inprocess = _cxa_demangle,
                   fallback = _fallback_demangle_many)::Union{String,Nothing}
    return _demangle_many([String(symbol)]; inprocess, fallback)[1]
end

"""
    _demangle_many(symbols; inprocess, fallback) -> Vector{Union{String,Nothing}}

`_demangle` of each of `symbols`, with every name the in-process demangler
refuses handed to `fallback` in ONE call (one process for the lot), never one
per symbol. Without an in-process demangler at all (no C++ runtime found), the
names go to GNU `c++filt` first, as they always did, and what it does not read
to `fallback`.
"""
function _demangle_many(symbols::AbstractVector; inprocess = _cxa_demangle,
                        fallback = _fallback_demangle_many)::Vector{Union{String,Nothing}}
    out = Union{String,Nothing}[inprocess(String(s)) for s in symbols]
    refused = String[String(symbols[i]) for i in eachindex(out) if out[i] === nothing && _is_itanium_name(symbols[i])]
    isempty(refused) && return out
    if inprocess === _cxa_demangle && _cxa_demangle_ptr() == C_NULL
        gnu = Dict(zip(refused, _cxxfilt_many("c++filt", refused)))
        for i in eachindex(out)
            out[i] === nothing && (out[i] = get(gnu, String(symbols[i]), nothing))
        end
        refused = String[r for r in refused if gnu[r] === nothing]
        isempty(refused) && return out
    end
    answers = Dict(zip(refused, fallback(refused)))
    for i in eachindex(out)
        out[i] === nothing && (out[i] = get(answers, String(symbols[i]), nothing))
    end
    return out
end

"Whether `s` is an Itanium mangled name (`_Z…`), the only thing a C++ demangler is asked."
_is_itanium_name(s::AbstractString)::Bool = startswith(s, "_Z")

"""
    _warm_demangler!(record_abi) -> Nothing

Every constructor and member function symbol `record_abi` declares, through
`_demangle_many` once, so the names the in-process demangler refuses are in
the fallback's per-process cache before the forced unit's plans ask
`_demangle` about each.
"""
function _warm_demangler!(record_abi::AbstractDict)::Nothing
    syms = String[]
    for entry in values(record_abi)
        entry isa AbstractDict || continue
        for key in ("constructors", "methods")
            rows = get(entry, key, nothing)
            rows isa AbstractVector || continue
            for r in rows
                r isa AbstractDict || continue
                s = String(get(r, "symbol", ""))
                _is_itanium_name(s) && push!(syms, s)
            end
        end
    end
    isempty(syms) || _demangle_many(unique!(syms))
    return nothing
end

"""
    _demangle_unread(pairs; demangle_many = _demangle_many) -> pairs

`nm`'s `(address, type, mangled, demangled)` rows (`_pair_nm_outputs`) with
every Itanium name `nm -C` printed back unread demangled by `_demangle_many`,
in one batch. `nm` is GNU binutils, whose demangler is as old as the
in-process one: the `Tn` names it cannot read reached the metadata as their
own `demangled`, and the function was named by its symbol. Rows `nm` read are
untouched, and so is the order, which is `nm`'s (`_order_like_listing`).
"""
function _demangle_unread(pairs::AbstractVector{NTuple{4,String}}; demangle_many = _demangle_many)
    unread = String[p[3] for p in pairs if p[3] == p[4] && _is_itanium_name(p[3])]
    isempty(unread) && return pairs
    read_now = Dict(zip(unread, demangle_many(unread)))
    return NTuple{4,String}[(p[3] == p[4] && (d = get(read_now, p[3], nothing)) !== nothing) ?
                            (p[1], p[2], p[3], d) : p for p in pairs]
end

const _FALLBACK_LOCK = ReentrantLock()
# Symbol => the fallback demangler's answer (`nothing`: it could not read it,
# or there is none). Per process: a symbol's demangling does not change.
const _FALLBACK_DEMANGLED = Dict{String,Union{String,Nothing}}()

"""
    _fallback_demangle_many(symbols) -> Vector{Union{String,Nothing}}

What the LLVM demangler (`llvm-cxxfilt`, `Tools`) reads of each of `symbols`,
normalised (`_normalize_llvm_demangling`), or `nothing`. The names it has not
been asked in this process go to it in one run; every answer, `nothing`
included, is kept, so a name is never asked twice. A host with no
`llvm-cxxfilt` (none on PATH and no bundled copy) answers `nothing` for every
name: the old behaviour, never an error.
"""
function _fallback_demangle_many(symbols::AbstractVector)::Vector{Union{String,Nothing}}
    syms = String[String(s) for s in symbols]
    lock(_FALLBACK_LOCK) do
        ask = unique!(String[s for s in syms if !haskey(_FALLBACK_DEMANGLED, s)])
        if !isempty(ask)
            for (s, d) in zip(ask, _cxxfilt_many("llvm-cxxfilt", ask))
                _FALLBACK_DEMANGLED[s] = d === nothing ? nothing : _normalize_llvm_demangling(d)
            end
        end
        return Union{String,Nothing}[_FALLBACK_DEMANGLED[s] for s in syms]
    end
end

"""
    _cxxfilt_many(tool, symbols) -> Vector{Union{String,Nothing}}

`tool` (`c++filt` or `llvm-cxxfilt`, resolved by `Tools`) run once over
`symbols`, one name a line on its stdin, and its answer per name: `nothing`
where it printed the name back (it could not read it), and for every name
when the tool is missing, fails, or answers a different number of lines.
`-n`: never strip a leading underscore, whatever the tool's default target.
"""
function _cxxfilt_many(tool::String, symbols::Vector{String})::Vector{Union{String,Nothing}}
    none = Union{String,Nothing}[nothing for _ in symbols]
    (isempty(symbols) || !Tools.have(tool)) && return none
    text = try
        read(pipeline(Tools.tool_cmd(`$tool -n`); stdin = IOBuffer(join(symbols, '\n') * "\n"),
                      stderr = devnull), String)
    catch
        return none
    end
    lines = split(chomp(text), '\n')
    length(lines) == length(symbols) || return none
    return Union{String,Nothing}[(l = String(rstrip(l, '\r')); (isempty(l) || l == s) ? nothing : l)
                                 for (s, l) in zip(symbols, lines)]
end

"""
    _normalize_llvm_demangling(text) -> String

The LLVM demangler's text spelled as the in-process one (libiberty's printer,
which libstdc++'s `__cxa_demangle` and GNU `c++filt` share) spells it, where
the two differ in a way a reader of demangled names can see. Measured
2026-12-12 over the 74,517 `_Z` symbols of the Hub's libraries both read:

  * `>>` closing two template argument lists is `> >` (libiberty avoids two
    `>` in a row; LLVM since 14 does not). An operator's own `>` is kept:
    `operator>>`, `operator->`.
  * A lambda is `{lambda(<params>)#<n>}`, not `'lambda<k>'(<params>)`, and an
    unnamed type `{unnamed type#<n>}`, not `'unnamed<k>'`: LLVM numbers from
    an empty suffix (`'lambda'` is the first, `'lambda0'` the second),
    libiberty from `#1`. `_param_list_paren` and `_qualified_name_parts` read
    the `{…}` form as one scope component.
  * A vector type is `T __vector(N)`, not `T vector[N]`: a `[` there would be
    read as an array.
  * A local entity's enclosing function template carries no return type:
    libiberty omits it (`f<int>()::{lambda()#1}`), LLVM prints it
    (`void f<int>()::'lambda'()`).

Left as LLVM spells them (no reader of a function's name is affected, and
the reach is the few names the in-process demangler refuses): an explicitly
mangled `std::basic_ostream<char, std::char_traits<char> >` LLVM shortens to
`std::ostream`, and the spelling of a `decltype` or `requires` expression.
"""
function _normalize_llvm_demangling(text::AbstractString)::String
    s = String(text)
    # A special name's phrase (`guard variable for `, `typeinfo for `, …) is
    # the same in both, and no part of the name after it.
    m = match(_SPECIAL_NAME_PHRASE, s)
    phrase = m === nothing ? "" : m.match
    s = s[ncodeunits(phrase) + 1:end]
    s = _respell_llvm_entities(s)
    s = replace(s, r" vector\[(\d+)\]" => s" __vector(\1)")
    s = replace(s, r"\bstd::nullptr_t\b" => "decltype(nullptr)")
    # `operator<` and `operator<<` with template arguments: libiberty puts a
    # space before the arguments' `<`, LLVM does not, which reads as
    # `operator<<` (`operator<<Eigen::…>` is `operator<` of `<Eigen::…>`).
    s = replace(s, r"\boperator<<<" => "operator<< <")
    s = replace(s, r"\boperator<<(?=[^(<= ])" => "operator< <")
    s = _space_closing_angles(s)
    return phrase * _strip_local_return_types(s)
end

const _SPECIAL_NAME_PHRASE = r"^(?:guard variable for |TLS (?:init|wrapper) function for |typeinfo (?:name )?for |vtable for |VTT for |construction vtable for |(?:non-virtual |virtual |covariant return )thunk to |reference temporary #\d+ for )"

# Every local name's enclosing function, wherever it is (the outermost name,
# or a template argument: `callable_vtable<auto f<…>(…)::{lambda()#1}>`),
# without the return type LLVM prints for it. An enclosing function is a
# parameter group followed by `::` (with its cv and ref qualifiers,
# `_LOCAL_SCOPE_TAIL`), never `(anonymous namespace)`; its name starts after
# the `<`, `,` or `(` that opens its component, or at the start of the text,
# and the return type is that component's text up to its last space outside
# brackets (`_strip_return_type`).
function _strip_local_return_types(s::String)::String
    occursin("::", s) || return s
    for _ in 1:64
        changed = false
        i = firstindex(s)
        while i <= lastindex(s)
            c = s[i]
            if c == 'o' && (t = _operator_token_at(s, i)) !== nothing && t[1] != "()"
                i = nextind(s, t[2]); continue
            end
            if c == '(' && (close = _matching_paren(s, i)) != 0 && close < lastindex(s) &&
               SubString(s, i, close) != "(anonymous namespace)" &&
               match(_LOCAL_SCOPE_TAIL, SubString(s, nextind(s, close))) !== nothing &&
               !occursin(r"(?:^|[^\w])decltype\s*$", SubString(s, 1, prevind(s, i)))
                start = _component_start(s, i)
                head = s[start:prevind(s, i)]
                nlead = ncodeunits(head) - ncodeunits(lstrip(head))
                body = String(lstrip(head))
                stripped = isempty(body) ? body : _strip_return_type(body)
                if !isempty(stripped) && stripped != body
                    s = s[1:prevind(s, start)] * head[1:nlead] * stripped * s[i:end]
                    changed = true
                    break
                end
            end
            i = nextind(s, i)
        end
        changed || break
    end
    return s
end

# The byte index where the component holding byte `i` starts: just after the
# nearest `<` or `,` that is not closed before `i`, or the start of `s`.
function _component_start(s::String, i::Int)::Int
    depth = 0
    j = prevind(s, i)
    while j >= firstindex(s)
        c = s[j]
        if c == '>' || c == ')' || c == '}'
            depth += 1
        elseif c == '<' || c == '(' || c == '{'
            depth == 0 && return nextind(s, j)
            depth -= 1
        elseif c == ',' && depth == 0
            return nextind(s, j)
        end
        j = prevind(s, j)
    end
    return firstindex(s)
end

# `'lambda<k>'(…)` → `{lambda(…)#n}` and `'unnamed<k>'` → `{unnamed type#n}`,
# `n` = 1 for no `k`, `k + 2` otherwise. A lambda's template head (`<…>`, a
# generic lambda) stays inside the braces with its parameter list.
function _respell_llvm_entities(s::String)::String
    occursin('\'', s) || return s
    io = IOBuffer()
    i = firstindex(s)
    while i <= lastindex(s)
        m = s[i] == '\'' ? match(r"^'(lambda|unnamed)(\d*)'", SubString(s, i)) : nothing
        if m === nothing
            write(io, s[i]); i = nextind(s, i); continue
        end
        n = isempty(m.captures[2]) ? 1 : parse(Int, m.captures[2]) + 2
        j = i + ncodeunits(m.match)
        if m.captures[1] == "unnamed"
            write(io, "{unnamed type#", string(n), "}")
            i = j; continue
        end
        # The lambda's own `<…>` (generic) and `(…)`.
        k = j
        if k <= lastindex(s) && s[k] == '<'
            d = 0
            while k <= lastindex(s)
                c = s[k]
                c == '<' ? (d += 1) : c == '>' ? (d -= 1) : nothing
                k = nextind(s, k)
                d == 0 && break
            end
        end
        close = (k <= lastindex(s) && s[k] == '(') ? _matching_paren(s, k) : 0
        if close == 0
            write(io, "{lambda", SubString(s, j, prevind(s, k)), "#", string(n), "}")
            i = k
        else
            # A generic lambda's `auto` parameters are `auto:1`, `auto:2`, … to
            # libiberty, the invented template parameters they are.
            a = 0
            params = replace(SubString(s, k, close), r"\bauto\b(?!:)" => _ -> "auto:" * string(a += 1))
            write(io, "{lambda", SubString(s, j, prevind(s, k)), params, "#", string(n), "}")
            i = nextind(s, close)
        end
    end
    return String(take!(io))
end

# A space between two `>` in a row, as libiberty prints a template argument
# list's close after another's; an operator token (`operator>>`, `operator->`)
# is copied as it is.
function _space_closing_angles(s::String)::String
    occursin(">>", s) || return s
    io = IOBuffer()
    prev = '\0'
    i = firstindex(s)
    while i <= lastindex(s)
        c = s[i]
        if c == 'o' && (t = _operator_token_at(s, i)) !== nothing
            write(io, SubString(s, i, t[2]))
            prev = s[t[2]]
            # An operator token ending in `>` (`operator>`, `operator->`)
            # followed by a template list's close is not two closes.
            prev == '>' && (prev = '\0')
            i = nextind(s, t[2])
            continue
        end
        c == '>' && prev == '>' && write(io, ' ')
        write(io, c)
        prev = c
        i = nextind(s, i)
    end
    return String(take!(io))
end

"""
    _after_abi_tags(sym, i) -> Int

The index in the mangled name `sym` just past the ABI tags that start at `i`,
or `i` when none does. A tag is `B`, a length, and that many characters
(`B5cxx11`, `B9nqe230104`), and tags follow one another. libc++ tags every
member it keeps out of its library's ABI (`_LIBCPP_HIDE_FROM_ABI`, the tag
naming the libc++ release), constructors included: `basic_string(const char*,
size_type, const allocator&)` is `…C4B9nqe230104EPKcyRKS4_` in libc++ 23.1.4's
DWARF. The length is read, not guessed, so a name that only looks like a tag
(`C4Buffer`) is none. Mangled names are ASCII.
"""
function _after_abi_tags(sym::AbstractString, i::Int)::Int
    s = codeunits(String(sym))
    n = length(s)
    while i <= n && s[i] == UInt8('B')
        j = i + 1
        len = 0
        while j <= n && UInt8('0') <= s[j] <= UInt8('9')
            len = 10len + Int(s[j] - UInt8('0'))
            j += 1
        end
        (j == i + 1 || len == 0 || j + len - 1 > n) && break
        i = j + len
    end
    return i
end

# =============================================================================
# ABI TAGS, READ ONE WAY
# -----------------------------------------------------------------------------
# A tag (`[[gnu::abi_tag("x")]]`, or one a function inherits from its return
# type: on libstdc++ `std::string` is `std::__cxx11::basic_string`, tagged
# `cxx11`, so `const std::string& text() const` is `text[abi:cxx11]() const`,
# `_ZNK2tg5Label4textB5cxx11Ev`) is part of a name's mangling and of its
# demangling, never of what a source file writes. Everything the generated
# units spell from a demangled name, and everything read back from their IR
# by a mangled name, goes through these helpers: `_without_abi_tags` for the
# spelling, `_source_name_at` (over `_after_abi_tags`) for a mangled name the
# unit made. The forced unit's member rows, the default-argument, virtual-call
# and heap rows, and `[types] instantiate`'s constants all read the tag here.
# =============================================================================

"A demangled name without its ABI tags (`name[abi:cxx11]`): source spells the member `name`, and the tag is part of its mangled name only."
_without_abi_tags(dm::AbstractString) = replace(String(dm), r"\[abi:[^\]]*\]" => "")

"""
    _source_name_at(sym, i) -> Union{Nothing,Tuple{String,Int}}

The `<source-name>` of the mangled name `sym` that starts at `i` (a length and
that many characters: `4text`), and the index just past it and the ABI tags
that follow it (`_after_abi_tags`): `("text", k)` for `4textB5cxx11Ev` at the
`4`, `k` at the `E`. `nothing` when no source name starts there.
"""
function _source_name_at(sym::AbstractString, i::Int)
    s = String(sym)
    n = ncodeunits(s)
    j = i
    len = 0
    while j <= n && UInt8('0') <= codeunit(s, j) <= UInt8('9')
        len = 10len + Int(codeunit(s, j) - UInt8('0'))
        j += 1
    end
    (j == i || len == 0 || j + len - 1 > n) && return nothing
    return (s[j:j+len-1], _after_abi_tags(s, j + len))
end

"""
    _forced_row_function(sym) -> Union{Nothing,Tuple{String,Char,Int}}

The namespace, kind and row of a function a generated unit writes in a
namespace of its own, one function per row (`replibuild_default::d<id>`,
`s<id>`, `replibuild_virtual::v<id>`, `replibuild_new::n<id>`,
`replibuild_check::c<id>`): `("replibuild_default", 's', 3)` for
`_ZN18replibuild_default2s3B5cxx11Ed`. A function returning a type with an
ABI tag its parameters do not carry has the tag after its name (`s3B5cxx11E`:
a static member's short call returning `std::string`), and an internal one an
`L` before it (`replibuild_check::c<id>`). `nothing` for any other name.
"""
function _forced_row_function(sym::AbstractString)
    s = String(sym)
    startswith(s, "_ZN") || return nothing
    a = _source_name_at(s, 4)
    a === nothing && return nothing
    (ns, k) = a
    startswith(ns, "replibuild_") || return nothing
    (k <= ncodeunits(s) && codeunit(s, k) == UInt8('L')) && (k += 1)
    b = _source_name_at(s, k)
    b === nothing && return nothing
    (fn, k) = b
    (k <= ncodeunits(s) && codeunit(s, k) == UInt8('E')) || return nothing
    m = match(r"^([a-z])(\d+)$", fn)
    m === nothing && return nothing
    return (ns, only(m.captures[1]), parse(Int, m.captures[2]))
end

"""
    _forced_row_constant(name, stem) -> Union{Nothing,Int}

The row of a `static` constant a generated unit holds a row's address in
(`RB_INSTANCE replibuild_instance_<k>`), from its mangled name: `_ZL`, the
source name `<stem><k>`, and the ABI tags of the constant's type, which hold
a function whose type names `std::string` (`_ZL21replibuild_instance_0B5cxx11`
under libstdc++). `nothing` for any other name.
"""
function _forced_row_constant(name::AbstractString, stem::AbstractString)
    s = String(name)
    startswith(s, "_ZL") || return nothing
    a = _source_name_at(s, 4)
    a === nothing && return nothing
    (id, k) = a
    (k == ncodeunits(s) + 1 && startswith(id, stem)) || return nothing
    rest = id[ncodeunits(stem)+1:end]
    occursin(r"^\d+$", rest) || return nothing
    return parse(Int, rest)
end

"""
    _structor_marker(sym, markers; follow = ('E',)) -> Union{Nothing,UnitRange{Int}}

Where the first constructor or destructor marker of `markers` (`"C1"`, `"C4"`,
`"D2"`, …) stands in the mangled name `sym`: a marker followed by its ABI tags,
if any (`_after_abi_tags`), and then by one of `follow` (`E` closing the
nested name; `I` opening a constructor template's arguments). `nothing` when
there is none. The first such position, as the regexes it replaces took it.
"""
function _structor_marker(sym::AbstractString, markers; follow = ('E',))
    s = String(sym)
    n = ncodeunits(s)
    for i in 1:n-2
        c = codeunit(s, i)
        (c == UInt8('C') || c == UInt8('D')) || continue
        d = codeunit(s, i + 1)
        # Asked of every member's linkage name the parser reads: no allocation.
        any(m -> codeunit(m, 1) == c && codeunit(m, 2) == d, markers) || continue
        k = _after_abi_tags(s, i + 2)
        (k <= n && Char(codeunit(s, k)) in follow) && return i:i+1
    end
    return nothing
end

"The symbol-table variants of a unified constructor key: `C1`, `C2`, `C3` for `C4`, ABI tags kept."
function _constructor_variants(c4_key::AbstractString)::Vector{String}
    r = _structor_marker(c4_key, ("C4",); follow = ('E', 'I'))
    r === nothing && return String[]
    s = String(c4_key)
    return [s[1:first(r)-1] * v * s[last(r)+1:end] for v in ("C1", "C2", "C3")]
end

"""
    _complete_object_constructor(sym) -> String

The complete-object constructor (`C1`) a wrapper calls for a constructor
spelled unified (`C4`, as the DWARF writes it) or as the base-object variant
(`C2`), ABI tags kept; any other symbol as given.
"""
function _complete_object_constructor(sym::AbstractString)::String
    s = String(sym)
    r = _structor_marker(s, ("C2", "C4"))
    r === nothing && return s
    return s[1:first(r)-1] * "C1" * s[last(r)+1:end]
end

"""
Return the index of the first '(' at angle-bracket depth 0, or 0 if not found.
This correctly handles template parameters like `std::vector<int, std::allocator<int>>`.
"""
function _find_toplevel_paren(s::String)::Int
    depth = 0
    skip_to = 0
    for (i, c) in enumerate(s)
        # A vector type's size is no parameter list (`_vector_token_end`).
        i <= skip_to && continue
        if c == '_' && (e = _vector_token_end(s, i)) != 0
            skip_to = e
            continue
        end
        if c == '<'
            depth += 1
        elseif c == '>'
            depth -= 1
        elseif c == '(' && depth == 0
            return i
        end
    end
    return 0
end

# ── Operator names in demangled text (2026-11-18) ────────────────────────────
# Every overloadable operator as the GNU demangler spells it after `operator`,
# longest first so `<<=` is never read as `<` and `->*` never as `-`.
const _OPERATOR_SYMBOL_TOKENS = sort!(String[
    "+", "-", "*", "/", "%", "^", "&", "|", "~", "!", "=", "<", ">", ",",
    "+=", "-=", "*=", "/=", "%=", "^=", "&=", "|=", "<<", ">>", "<<=", ">>=",
    "==", "!=", "<=", ">=", "<=>", "&&", "||", "++", "--", "->", "->*", "()", "[]",
]; by = length, rev = true)
# The operators spelled as words, after a space: `operator new[]`.
const _OPERATOR_WORD_TOKENS = ["new[]", "delete[]", "new", "delete", "co_await"]

_is_ident_char(c::Char) = isletter(c) || isdigit(c) || c == '_' || c == '$'

"""
    _operator_token_at(s, i) -> Union{Nothing,Tuple{String,Int}}

When the keyword `operator` starts at byte `i` of the demangled spelling `s`,
as a whole word, the operator it names and the byte index of that token's last
character; otherwise `nothing`. The token is one of `_OPERATOR_SYMBOL_TOKENS`,
one of `_OPERATOR_WORD_TOKENS`, `"\\"\\""` for a literal operator (its suffix,
`_km` in `operator"" _km`, follows and is not part of the token), or `""` with
the keyword's own last byte: a conversion operator (`operator bool`, whose type
follows), or `operator` with nothing after it, which is how the build spells
every `operator()` (cut at its paren, `_param_list_paren`).

A scan that tracks `<>` depth reads the `<` of `operator<` as a template
bracket that never closes, so every such scan asks this first and steps over
the token. GNU writes a space between an operator ending in `<` and its own
template arguments (`operator< <int>`), which is what makes the longest match
sound.
"""
function _operator_token_at(s::AbstractString, i::Int)::Union{Nothing,Tuple{String,Int}}
    ncodeunits(s) - i + 1 >= 8 || return nothing
    all(k -> codeunit(s, i + k - 1) == codeunit("operator", k), 1:8) || return nothing
    i > firstindex(s) && _is_ident_char(s[prevind(s, i)]) && return nothing
    kw_end = i + 7
    j = nextind(s, kw_end)
    j > lastindex(s) && return ("", kw_end)
    _is_ident_char(s[j]) && return nothing
    rest = SubString(s, j)
    for t in _OPERATOR_SYMBOL_TOKENS
        startswith(rest, t) && return (t, j + ncodeunits(t) - 1)
    end
    startswith(rest, "\"\"") && return ("\"\"", j + 1)
    if s[j] == ' '
        k = j
        while k <= lastindex(s) && s[k] == ' '
            k = nextind(s, k)
        end
        after = SubString(s, k)
        for w in _OPERATOR_WORD_TOKENS
            startswith(after, w) || continue
            e = k + ncodeunits(w)
            (e > lastindex(s) || !_is_ident_char(s[e])) && return (w, e - 1)
        end
    end
    return ("", kw_end)
end

"""
    _vector_token_end(s, i) -> Int

The byte index of the `)` closing a vector type's size when `s` holds the
token `__vector(N)` at `i` (`double __vector(2)`: how both demanglers spell a
GCC/clang vector type, `_normalize_llvm_demangling`), else 0. A scan for a
function's own parameter list steps over it, as over an operator's token:
Itanium mangles a function template's return type, the demangler prints it
first, and `double __vector(2) vx::splat<double __vector(2)>(double)` cut at
the first `(` was a function named `__vector` with no class.
"""
function _vector_token_end(s::AbstractString, i::Int)::Int
    tok = "__vector("
    (checkbounds(Bool, s, i) && isvalid(s, i)) || return 0
    ncodeunits(s) - i + 1 > ncodeunits(tok) || return 0
    all(k -> codeunit(s, i + k - 1) == codeunit(tok, k), 1:ncodeunits(tok)) || return 0
    i > firstindex(s) && _is_ident_char(s[prevind(s, i)]) && return 0
    j = i + ncodeunits(tok)
    k = j
    while k <= lastindex(s) && isdigit(s[k])
        k = nextind(s, k)
    end
    (k > j && k <= lastindex(s) && s[k] == ')') || return 0
    return k
end

# First '(' at or after byte index `from` that is outside `<>` and `{}`. Angle
# depth is unclamped, exactly as in `_find_toplevel_paren`. An operator's own
# token is stepped over (`_operator_token_at`), so `operator<` no longer hides
# every later '('; `operator()`'s paren is not, and is the one returned. A
# vector type's `__vector(N)` is stepped over too (`_vector_token_end`).
# Braces are what `{lambda(int)#1}` needs.
function _next_toplevel_paren(s::String, from::Int)::Int
    angle = 0
    brace = 0
    i = from
    n = lastindex(s)
    while i <= n
        c = s[i]
        if c == 'o' && (t = _operator_token_at(s, i)) !== nothing && t[1] != "()"
            i = nextind(s, t[2])
            continue
        end
        if c == '_' && (e = _vector_token_end(s, i)) != 0
            i = nextind(s, e)
            continue
        end
        if c == '<'
            angle += 1
        elseif c == '>'
            angle -= 1
        elseif c == '{'
            brace += 1
        elseif c == '}'
            brace = max(0, brace - 1)
        elseif c == '(' && angle == 0 && brace == 0
            return i
        end
        i = nextind(s, i)
    end
    return 0
end

# The ')' closing the '(' at `open`, counting parens only (demangler output
# balances them; it does not balance `<>`). 0 if unbalanced.
function _matching_paren(s::String, open::Int)::Int
    depth = 0
    i = open
    n = lastindex(s)
    while i <= n
        c = s[i]
        if c == '('
            depth += 1
        elseif c == ')'
            depth -= 1
            depth == 0 && return i
        end
        i = nextind(s, i)
    end
    return 0
end

# What GNU prints between an enclosing function's `)` and the `::` of a local
# entity: its cv- and ref-qualifiers (`A::f() const &::{lambda()#1}`).
const _LOCAL_SCOPE_TAIL = r"^(?:\s*(?:const|volatile|restrict|&&|&))*::"

"""
    _param_list_paren(demangled) -> (open, local)

`open` is the byte index of the `(` that opens the function's OWN parameter
list, 0 if there is none. `local` is the `(` of the outermost enclosing
function when the symbol is a local entity, else 0.

`_find_toplevel_paren` (the first `(` outside `<>`) is that paren except where
the GNU demangler puts a paren group in front of it at depth 0. Two shapes
occur, and both are skipped:

  * **A `decltype (…)` return type.** `decltype ({parm#1}(0))
    fmt::v12::loc_value::visit<…>(…)` cut at the decltype's `(` gave the prefix
    `"decltype "`, and the return-type strip left name and class `""`.
  * **A parenthesized scope**, i.e. a group followed by cv/ref qualifiers and
    `::`. A local entity's enclosing function
    (`write_fixed<…>(…)::{lambda(…)#3}::operator()(…) const`) is one, and cutting
    there gave every lambda in `write_fixed` that function's name and scope, so
    they collapsed onto one Julia name. `(anonymous namespace)::` is the other.

After a skipped group the search resumes past it, ignoring the `(` inside
`{lambda(…)#N}`. `operator()`'s own `()` is part of its name, so what decides
there is the group after it. The name still cuts at `operator(`, which is the
spelling every `operator()` already has (name `"operator"`).

Every other shape gets the first candidate back unchanged: a group followed by
anything else, no later `(`, unbalanced parens. The first candidate is
`_find_toplevel_paren`'s answer, except that a `(` inside `{…}` does not count,
and an operator's token is stepped over (`_operator_token_at`): until
2026-11-18 the open `<` of `operator<`, `<<`, `<=`, `<<=` and the `>` of
`->`, `->*` hid the parameter list, so the name came out as
`operator<(geo::Vec3 const&) const` and the Julia name was made from the
parameters. Only a name with a `{…}` scope before
any paren can tell the two apart (a namespace-scope lambda,
`f::{lambda()#1}::operator()() const`). Hub names depend on that answer.
"""
function _param_list_paren(s::String)::Tuple{Int,Int}
    first_open = _next_toplevel_paren(s, firstindex(s))
    open = first_open
    local_open = 0
    while open != 0
        close = _matching_paren(s, open)
        close == 0 && break
        group_end = close
        if close == nextind(s, open) &&
           occursin(r"(?:^|[^\w])operator$", SubString(s, 1, prevind(s, open)))
            after = nextind(s, close)
            (after <= lastindex(s) && s[after] == '(') || return (open, local_open)
            group_end = _matching_paren(s, after)
            group_end == 0 && break
        end
        if occursin(r"(?:^|[^\w])decltype\s*$", SubString(s, 1, prevind(s, open)))
            resume = nextind(s, group_end)
        else
            m = match(_LOCAL_SCOPE_TAIL, SubString(s, nextind(s, group_end)))
            m === nothing && return (open, local_open)
            if local_open == 0 && SubString(s, open, close) != "(anonymous namespace)"
                local_open = open
            end
            resume = nextind(s, group_end) + ncodeunits(m.match)
        end
        open = _next_toplevel_paren(s, resume)
    end
    return (first_open, 0)
end

"""
Return the function-name prefix of a demangled signature, i.e. the portion before
its own parameter list (see [`_param_list_paren`]).  For `"Calculator::compute(int)"`
this is `"Calculator::compute"`; for `"sum_vector(std::vector<int>)"` this is `"sum_vector"`.
"""
function _name_prefix(demangled::String)::String
    p, _ = _param_list_paren(demangled)
    return p == 0 ? demangled : demangled[1:prevind(demangled, p)]
end

"""
    _strip_return_type(prefix) -> String

Drop a leading return type from a demangled function-name prefix:
`"bool gguf_reader::read<int>"` → `"gguf_reader::read<int>"`.

Itanium mangles a function **template's** return type into the symbol, so the
demangler prints it — ordinary functions carry none. The return type ends at the
last space outside `<>`/`()`/`{}`, which is enough even when it is itself qualified
(`std::enable_if<std::is_integral<unsigned int>::value, bool>::type`), or is a
`decltype (…)`. `{}` is for `{unnamed type#1}`.

An **operator** is the only C++ name that legitimately contains a top-level
space (`operator bool`, `operator void (*)(…)`, `operator new`, `operator< <int>`),
and cutting at its space would eat the name. So when the name is an operator
(`_own_operator_keyword`), only a space before its keyword can end a return
type: `bool geo::V::operator< <int>` → `geo::V::operator< <int>`. Until
2026-11-18 any prefix containing `operator` came back whole, and an operator
template's class was `bool geo::V`, which no receiver gate recognises. A
prefix holding `operator` in no operator position (`my_operator`, or inside
template arguments only) still comes back whole, as it always has.
"""
function _strip_return_type(prefix::AbstractString)::String
    n = lastindex(prefix)
    if occursin("operator", prefix)
        k = _own_operator_keyword(prefix)
        k == 0 && return String(prefix)
        n = prevind(prefix, k)
    end
    depth = 0
    cut = 0
    i = firstindex(prefix)
    while i <= n
        c = prefix[i]
        if c == 'o' && (t = _operator_token_at(prefix, i)) !== nothing
            i = nextind(prefix, t[2])
            continue
        end
        if c == '<' || c == '(' || c == '{'
            depth += 1
        elseif c == '>' || c == ')' || c == '}'
            depth = max(0, depth - 1)
        elseif depth == 0 && c == ' '
            cut = i
        end
        i = nextind(prefix, i)
    end
    cut == 0 && return String(prefix)
    return String(strip(prefix[nextind(prefix, cut):end]))
end

"""
    _own_operator_keyword(prefix) -> Int

The byte index of the last `operator` keyword outside `<>`/`()`/`{}` in a
demangled function-name prefix, 0 if there is none. In a prefix (the name cut
before its own parameter list) that is the function's own name: no scope
before it can be an operator except an enclosing function's, which
`_qualified_name_parts` strips separately. Operator tokens are stepped over
(`_operator_token_at`), so `<` in `operator<` does not open a bracket.
"""
function _own_operator_keyword(prefix::AbstractString)::Int
    depth = 0
    found = 0
    i = firstindex(prefix)
    n = lastindex(prefix)
    while i <= n
        c = prefix[i]
        if c == 'o' && (t = _operator_token_at(prefix, i)) !== nothing
            depth == 0 && (found = i)
            i = nextind(prefix, t[2])
            continue
        end
        if c == '<' || c == '(' || c == '{'
            depth += 1
        elseif c == '>' || c == ')' || c == '}'
            depth = max(0, depth - 1)
        end
        i = nextind(prefix, i)
    end
    return found
end

"""
    _qualified_name_parts(demangled) -> Vector{String}

The `::`-separated components of a demangled signature's qualified name, with any
leading return type removed and template arguments left intact:
`"bool gguf_reader::read<std::vector<int> >(…)"` → `["gguf_reader", "read<std::vector<int> >"]`.

`extract_class_name` and `extract_function_name` both derive from this one
function, so they cannot disagree about where the scope ends.

The obvious `split(prefix, "::")` this replaces got two things wrong, both live
in the Hub until 2026-08-13:

  * **Template arguments contain `::`.** A flat split cuts inside them, so
    `llama_model_loader::get_arr<std::vector<int, std::allocator<int> > >` yielded
    class `"bool llama_model_loader::get_arr<std::vector<int, std"` and name
    `"allocator<int> > >"`. Splitting is angle-bracket- and paren-depth aware
    (depth clamps at 0 so `operator>` / `operator->` cannot drive it negative).

  * **The return type of a function template.** The scope came out
    `"bool gguf_reader"`; no aggregate is named that, so neither receiver gate
    (`FunctionGen._has_receiver`, `GeneratorCpp`'s `struct_types` check)
    synthesized `this` and every argument shifted one register — the silent
    direction. Measured: **62 methods gained a receiver, 0 lost one** across
    box2d (4), llamacpp (48), pugixml (8), tinyxml2 (2).

A **local entity** keeps its enclosing function's signature in the scope, as
the demangler prints it (`class` is the demangler's prefix):
`"fmt::v12::detail::write_fixed<…>(…)::{lambda(fmt::v12::basic_appender<char>)#3}::operator()(…) const"`
→ class `"fmt::v12::detail::write_fixed<…>(…)::{lambda(fmt::v12::basic_appender<char>)#3}"`,
name `"operator"`. Only the outermost name can carry a return type
(`void foo()::Bar::baz<int>()`), and the enclosing function's qualifiers
(`A::f() const::…`) contain a depth-0 space, so the strip is applied to the part
before the enclosing function's `(` only. See [`_param_list_paren`] for the
`decltype` return type and the local-entity cut.
"""
function _qualified_name_parts(demangled::AbstractString)::Vector{String}
    s = String(demangled)
    open, local_open = _param_list_paren(s)
    prefix = if local_open == 0
        _strip_return_type(open == 0 ? s : s[1:prevind(s, open)])
    else
        _strip_return_type(s[1:prevind(s, local_open)]) * s[local_open:prevind(s, open)]
    end
    out = String[]
    depth = 0
    start = firstindex(prefix)
    i = start
    n = lastindex(prefix)
    while i <= n
        c = prefix[i]
        # An operator's token is not a bracket (`A::operator<(int) const::{lambda()#1}`).
        if c == 'o' && (t = _operator_token_at(prefix, i)) !== nothing
            i = nextind(prefix, t[2])
            continue
        end
        if c == '<' || c == '(' || c == '{'
            depth += 1
        elseif c == '>' || c == ')' || c == '}'
            depth = max(0, depth - 1)
        elseif depth == 0 && c == ':' && i < n && prefix[nextind(prefix, i)] == ':'
            push!(out, String(prefix[start:prevind(prefix, i)]))
            i = nextind(prefix, i)
            start = nextind(prefix, i)
        end
        i = nextind(prefix, i)
    end
    push!(out, String(prefix[start:end]))
    return out
end

"""
    _variable_template_args(symbol, name) -> Union{Nothing,String}

The template arguments of the variable `symbol`, whose DWARF name is `name`,
as the demangler writes them (`<ty::A>`, `<-3>`), or `nothing` for a variable
that is no instance of a template. clang names every instance of a variable
template, and of a static data member template, by the template's bare name:
which instance a variable is, only its symbol says.
"""
function _variable_template_args(symbol::AbstractString, name::AbstractString)::Union{Nothing,String}
    _is_itanium_name(symbol) || return nothing
    dm = _demangle(symbol)
    dm === nothing && return nothing
    last_part = last(_qualified_name_parts(_without_abi_tags(dm)))
    return startswith(last_part, name * "<") && endswith(last_part, ">") ? last_part[ncodeunits(name)+1:end] : nothing
end

"""
    _own_signature(demangled) -> String

A function's printed C++ name as its own: qualified name, parameter list and
trailing qualifiers, WITHOUT a return type. The Itanium ABI writes the return
type into the symbol of a function template's instance and of no other
function, so a demangler prints
`ns::detail::traits<double>::type ns::bessel<double>(double)` where an
ordinary function is `ns::bessel(double)`.

**A `[wrap] exclude_symbols` pattern is matched against this spelling, never
against the demangler's raw text** (2026-12-19). Matched raw, `ns::detail::*`
also took every function RETURNING a type of that namespace (the Hub's
boostmath: `cyl_bessel_j`, `cyl_bessel_k` and `cyl_neumann` return
`detail::bessel_traits<…>::result_type`), and a namespace's own function
templates needed a second pattern for the return type printed in front
(earcut's `"* mapbox::detail::*"`).

The cut is `_qualified_name_parts`' own (`_param_list_paren`,
`_strip_return_type`), so a function is matched by the name it is given. Text
with no parameter list (a C name, `vtable for X`) comes back unchanged.
"""
function _own_signature(demangled::AbstractString)::String
    s = String(demangled)
    open, local_open = _param_list_paren(s)
    open == 0 && return s
    cut = local_open == 0 ? open : local_open
    return _strip_return_type(s[1:prevind(s, cut)]) * s[cut:end]
end

"""
Extract function name from demangled signature.
Example: "Calculator::compute(int, int, char)" -> "compute"
Example: "sum_vector(std::vector<int, std::allocator<int> > const&)" -> "sum_vector"
Example: "bool gguf_reader::read<std::vector<int> >(...)" -> "read<std::vector<int> >"
"""
function extract_function_name(demangled::String)::String
    return String(strip(_qualified_name_parts(demangled)[end]))
end

"""
Extract class name from method signature (only considers '::' in the function-name prefix).
Example: "Calculator::compute(int, int)" -> "Calculator"
Example: "sum_vector(std::vector<int> const&)"  -> ""  (free function)
Example: "bool gguf_reader::read<int>(...)"     -> "gguf_reader"  (NOT "bool gguf_reader")
"""
function extract_class_name(demangled::String)::String
    parts = _qualified_name_parts(demangled)
    length(parts) >= 2 || return ""
    return join(parts[1:end-1], "::")
end
