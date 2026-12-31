# Wrapper/Utils/CStrings.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# The Cstring policy: `_cstring_wrapper_pair`, `_cstring_param_arg`, and which
# pointers are C strings.

# =============================================================================
# CSTRING RETURN POLICY
# =============================================================================

"""
    _libc_free_block(lib_path; crt_dll=_pe_crt_dll(lib_path)) -> String

Module-level source for `libc_free(ptr)`, spliced into every generated wrapper by
both generators: release memory the library allocated, through the library's own
C runtime. On Windows Julia's `Libc.free` is msvcrt's while a RepliBuild-built DLL
allocates from the UCRT, so `Libc.free` on its buffers corrupts the heap (mpack's
growable writer died with STATUS_HEAP_CORRUPTION). Elsewhere, and when the
runtime cannot be identified, it is `Libc.free`.
"""
function _libc_free_block(lib_path::AbstractString;
                          crt_dll::Union{Nothing,String}=_pe_crt_dll(String(lib_path)))::String
    body = crt_dll === nothing ?
        "libc_free(ptr::Ptr) = Libc.free(ptr)" :
        "libc_free(ptr::Ptr) = ccall((:free, $(repr(crt_dll))), Cvoid, (Ptr{Cvoid},), ptr)"
    # The cstring policy hands over a Cstring, which ccall will not convert to Ptr.
    body *= "\nlibc_free(ptr::Cstring) = libc_free(Base.reinterpret(Ptr{Cvoid}, ptr))"
    return """
    # ── Freeing what the library allocated ─────────────────────────────────────
    \"\"\"
        libc_free(ptr)

    Release a buffer the library allocated with malloc/calloc/realloc. Use this,
    not `Libc.free`: on Windows Julia's `Libc.free` belongs to msvcrt.dll and this
    library allocates from $(crt_dll === nothing ? "the same C runtime as Julia" : crt_dll),
    and freeing into the wrong heap corrupts it.
    \"\"\"
    $body
    """
end

"""
    _cstring_policy_lines(free_sym; indent="    ", text="unsafe_string(ptr)") -> String

Shared body for every `Cstring`-returning wrapper, applied after the call
result is bound to `ptr`:

- `NULL` → `nothing` (a NULL `char*` is a value in C APIs, not an error)
- otherwise copy to a Julia `String`
- when `free_sym` is nonempty the C buffer is released through that library
  symbol after the copy — declared per function in `[wrap.cstring_owned]`
  (`funcname = "free_symbol"`), because ownership of a returned `char*` is
  not recoverable from DWARF.

Every emission site (base wrapper, array convenience, vararg base and typed
overloads, C and C++ generators) splices these same lines so the policy
cannot drift between sites again.
"""
function _cstring_policy_lines(free_sym::String; indent::String="    ", text::AbstractString="unsafe_string(ptr)")::String
    # Plain `free` is the C runtime's, not the library's: a DLL does not export
    # what it imports, so looking it up through LIBRARY_PATH fails on Windows.
    free_line = isempty(free_sym) ? "" :
        free_sym == "free" ? "$(indent)libc_free(ptr)\n" :
        "$(indent)ccall((:$(free_sym), LIBRARY_PATH), Cvoid, (Cstring,), ptr)\n"
    return "$(indent)ptr == C_NULL && return nothing\n" *
           "$(indent)s = $text\n" *
           free_line *
           "$(indent)return s"
end

"""
    _cstring_block(call, free_sym; text="Base.unsafe_string(ptr)") -> String

The policy of `_cstring_policy_lines` as one expression around `call`, for a
body that copies the characters inside the call (`_within_call`): nothing in it
may leave the function, since an array the call wrote is written back after it.
"""
function _cstring_block(call::AbstractString, free_sym::String; text::AbstractString="Base.unsafe_string(ptr)")::String
    isempty(free_sym) && return """
    begin
            ptr = $call
            ptr == C_NULL ? nothing : $text
        end"""
    free = free_sym == "free" ? "libc_free(ptr)" : "ccall((:$(free_sym), LIBRARY_PATH), Cvoid, (Cstring,), ptr)"
    return """
    begin
            ptr = $call
            ptr == C_NULL ? nothing : begin
                _rb_text = $text
                $free
                _rb_text
            end
        end"""
end

"""
    _within_call(raw, held, ends; checked, written) -> nothing | Function

Where a return that is an address into C++ memory is read, for a call the
wrapper builds something for. The address may be of an argument
(`const std::string& pick(const std::string& a, …)` returns `a`), and an
argument made from a Julia string or vector is a C++ object that ends with the
call: read after that, the result was freed memory, with no error. So the read
belongs inside the `try` whose `finally` ends them.

`raw` is the call, `held` the locals it was built from (what a `GC.@preserve`
keeps), `ends` the statements that end them. `checked` writes what goes around
the call alone (a Julia error a callback kept is thrown), `written` what goes
around the finished read (an array is written back). The answer takes `block`,
which writes the read around the call's text (`_reference_block`,
`_cstring_block`), and gives the whole expression: a kept Julia error is thrown
before anything is read, the read is done before an array is written back, and
all of it before anything is ended. `nothing` where the call has nothing of its
own: such a body reads its return after the call, as it always did.

Every return the wrapper reads through an address goes through this one, a new
one too: the read is never written after a `_with_strings` call.
"""
function _within_call(raw::AbstractString, held::Vector{String}, ends::Vector{String};
                      checked = identity, written = identity)::Union{Nothing,Function}
    isempty(held) && return nothing
    call = checked(String(raw))
    return function (block)
        read = written("GC.@preserve $(join(held, " ")) $(block(call))")
        return isempty(ends) ? "($read)" : "(try $read finally $(join(ends, "; ")) end)"
    end
end

# What the docstring of an address (`<name>_ptr`) says where the call builds
# its arguments: the address may be of one of them.
_temporary_address_doc(within) = within === nothing ? "" :
    "\nAn argument made from a Julia value ends with the call: an address into one is\nnot good after it."

# The ccall types a string passes at: a pointer to bytes, whatever the header
# calls them (`char`, `unsigned char`, a typedef of either).
_is_byte_pointer(ccall_type::AbstractString) = ccall_type in ("Ptr{UInt8}", "Ptr{Int8}", "Ptr{Cchar}", "Cstring")

"""
    _text_arguments(names, ccall_types) -> Vector{String}

Of a plain `ccall`'s arguments (the locals `names`, each passed at the type
beside it), those whose characters a returned `char*` may point into: a string
or a byte buffer. `strchr`, `strstr` and `strcpy` return one, and nothing else
holds it once the call has returned: the copy `cstring_arg` makes of a
`SubString` is a local of the wrapper, and an inlined wrapper's `String` is one
of the caller's, dead after its last use. `unsafe_string` allocates before it
copies, so a collection freed what it was about to read (found 2026-12-24).

They are the `held` of `_within_call`. That costs a wrapper given a `String`, a
`Ptr` or an integer no GC frame, which it must not have (a function that leaves
by `longjmp`; `JITManager.cstring_arg`): `ccall` roots the same values for the
call already, and a value that is the function's own argument is its caller's
to root. Never hold anything here that the call itself does not take.
"""
_text_arguments(names, ccall_types)::Vector{String} =
    String[n for (n, t) in zip(names, ccall_types) if _is_byte_pointer(t)]

"""
    _points_to_plain_char(c_type) -> Bool

Whether the C spelling `c_type` is a pointer to plain `char`, cv-qualifiers
off on both levels: the one type C writes text with. Only such a pointer is a
C string, in a parameter (every `ccall` path converts an `AbstractString`
there with `JITManager.cstring_arg`, Tier 2 tells `pointer_arg` `Cstring`) and
in a return (`_signed_char_returns!`). `signed char*`, `unsigned char*`,
`int8_t*`, `char**` and a `char&` are data. A spelling this cannot read (a
typedef of `char*`) answers `false`, so it keeps what it had before.
"""
function _points_to_plain_char(c_type::AbstractString)::Bool
    FG = JLCSIRGenerator.FunctionGen
    t = FG._strip_top_cv(c_type)
    endswith(t, "*") || return false
    return FG._strip_top_cv(chop(t)) == "char"
end

"""
    _points_to_writable_char(c_type) -> Bool

A pointer to plain `char` (`_points_to_plain_char`) whose pointee is not
`const`: `char *`, `volatile char *`, never `const char *` or `char const *`.
The function may write through it, so a Julia string is refused there
(`JITManager.char_buffer_arg`, Tier 2's `CharBuffer`). Read off the spelling
before the last `*`, since `FunctionGen._strip_top_cv` drops a leading `const`.
"""
function _points_to_writable_char(c_type::AbstractString)::Bool
    _points_to_plain_char(c_type) || return false
    t = strip(c_type)
    i = findlast('*', t)
    i === nothing && return false
    return !occursin(r"\bconst\b", t[1:prevind(t, i)])
end

# `void*`, `const void*`, and a `char const*` the metadata knows from a demangled
# name alone (its ccall type is then `Ptr{Cvoid}`): where C takes any `char*`.
_points_to_void_or_char(c_type::AbstractString)::Bool =
    replace(c_type, r"\b(?:const|volatile|restrict)\b|\s+" => "") in ("void*", "char*")

"""
    _cstring_param_arg(name, c_type, ccall_type) -> Union{String,Nothing}

The expression a `ccall` path binds a parameter's argument to before the call,
or `nothing` for the name itself: `RepliBuild.JITManager.cstring_arg(name)`
for a pointer to plain `char` (`_points_to_plain_char`) whose ccall type is a
byte pointer, so a string there has Julia's `Cstring` semantics (a `SubString`
copied and NUL-terminated, an embedded NUL refused) while a `Ptr`, a `Ref`, a
byte vector pass as before. The ccall type stays the byte pointer: as `Cstring`
it would refuse those. A pointer whose `char` is not `const`
(`_points_to_writable_char`) is a buffer the function may write into, and binds
`RepliBuild.JITManager.char_buffer_arg(name)` instead, which refuses a Julia
string and passes the rest as `cstring_arg` does. A `void*` binds
`RepliBuild.JITManager.void_pointer_arg(name)`, which takes the `Cstring` a
`<name>_ptr` function returned and passes everything else as it came. GeneratorC, GeneratorCpp's
`ccall` path and the `[wrap.varargs]` fixed parameters all ask this.
"""
function _cstring_param_arg(name::AbstractString, c_type::AbstractString,
                            ccall_type::AbstractString)::Union{String,Nothing}
    ccall_type == "Ptr{Cvoid}" && _points_to_void_or_char(c_type) &&
        return "RepliBuild.JITManager.void_pointer_arg($name)"
    _is_byte_pointer(ccall_type) || return nothing
    _points_to_plain_char(c_type) || return nothing
    _points_to_writable_char(c_type) && return "RepliBuild.JITManager.char_buffer_arg($name)"
    return "RepliBuild.JITManager.cstring_arg($name)"
end

"""
    _signed_char_returns!(metadata) -> Int

Give a function that returns a pointer to `signed char` the return type
`Ptr{Int8}`: bytes, not text. The build has mapped it so since 2026-11-18
(`Compiler.dwarf_type_to_julia`); metadata written before says `Cstring`, and
then the wrapper copied `{-1, -2, 0}` into the `String` `"\\xff\\xfe"`. The
return's `c_type` is what tells the two apart (`const signed char*` against
`const char*`), and only a spelling that names `signed char` is rewritten, so
a `char*` return, or one spelled through a typedef, keeps the Cstring policy.
Run before either generator, so every tier sees one answer. Returns the count.
"""
function _signed_char_returns!(metadata::AbstractDict)::Int
    FG = JLCSIRGenerator.FunctionGen
    n = 0
    for f in get(metadata, "functions", Any[])
        f isa AbstractDict || continue
        rt = get(f, "return_type", nothing)
        rt isa AbstractDict && get(rt, "julia_type", "") == "Cstring" || continue
        t = FG._strip_top_cv(String(get(rt, "c_type", "")))
        (endswith(t, "*") && FG._strip_top_cv(chop(t)) == "signed char") || continue
        rt["julia_type"] = "Ptr{Int8}"
        n += 1
    end
    return n
end

"""
    _cstring_wrapper_pair(julia_name, param_sig, raw_bind, raw_return, free_sym;
                          doc_comment="") -> String

The COMPLETE emission for a `char*`-returning function: the policy wrapper
(`Union{String,Nothing}`) and its raw `<name>_ptr` sibling, as one chunk.

The dispatch tier supplies only the two call bodies — `raw_bind` leaves the raw
pointer in a local named `ptr`, `raw_return` returns it directly — and decides
nothing else. The NULL policy, the copy, the `[wrap.cstring_owned]` free, the
`_ptr` sibling and its docstring are derived here, once, for every tier and both
generators.

`within` is given where the characters may be an argument's (`_within_call`: a
call that builds its arguments, a plain `ccall` that takes a string): they are
copied before it is ended or let go, and the policy is one expression inside
the call (`_cstring_block`), after `head`. Without it the text is `raw_bind` and
`_cstring_policy_lines`.

`text` is the expression that copies the characters at `ptr` where they do not run to
a NUL: a member of a view of characters (`_view_characters_text`). NULL, the free and
the sibling are the same.

**Why this is one function and not a branch in each caller.** It used to be
inline in the ccall path of both generators, so the C++ MLIR-dispatch path —
which `continue`s past that code — emitted a bare `Cstring` instead: 77
functions across five Hub packages returned an unwrapped pointer with no `_ptr`
sibling, and any `[wrap.cstring_owned]` declaration on one of them was silently
ignored (found 2026-08-12). A tier decides HOW to call, never how the result is
presented. [`_assert_cstring_policy`](@ref) enforces that on the way out.
"""
function _cstring_wrapper_pair(julia_name::AbstractString, param_sig::AbstractString,
                               raw_bind::AbstractString, raw_return::AbstractString,
                               free_sym::AbstractString; doc_comment::AbstractString="",
                               head::AbstractString="", within::Union{Nothing,Function}=nothing,
                               text::Union{Nothing,AbstractString}=nothing)::String
    as = text === nothing ? (;) : (; text)
    body = within === nothing ? "$raw_bind\n$(_cstring_policy_lines(String(free_sym); as...))" :
                                "$(head)return " * within(c -> _cstring_block(c, String(free_sym); as...))
    owned_note = isempty(free_sym) ? "" : ", NOT freed — caller owns the buffer"
    return """
    $doc_comment
    function $julia_name($param_sig)::Union{String,Nothing}
    $body
    end

    \"\"\"
        $(julia_name)_ptr($param_sig) -> Cstring

    Raw-pointer variant of `$julia_name`: returns the C `char*` unchanged
    (no copy, no NULL check$(owned_note)).$(_temporary_address_doc(within))
    \"\"\"
    function $(julia_name)_ptr($param_sig)::Cstring
    $raw_return
    end

    """
end
