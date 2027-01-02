# =============================================================================
# HIGH-LEVEL WRAPPER API
# =============================================================================

"""
    wrap_library(config::RepliBuildConfig, library_path::String;
                 headers::Vector{String}=String[],
                 generate_tests::Bool=false,
                 generate_docs::Bool=true,
                 aot_compile=nothing)

Generate Julia wrapper for compiled library.

Wraps from the DWARF metadata (`compilation_metadata.json`) that `build` writes
beside the library, and refuses when that file is missing.

With `[compile] aot_thunks = true`, a C++ wrap ends by compiling the thunks its
call sites bind into `lib<name>_thunks.<ext>` (`ThunkBuilder.build_aot_thunks`),
from the thunk set the generator has just decided. When that compile fails, the
wrapper is generated again with JIT dispatch.

# Arguments
- `config`: RepliBuildConfig with wrapper settings
- `library_path`: Path to compiled library (.so, .dylib, .dll)
- `headers`: Header files the Clang.jl walk starts from. NOT unused — this is
  what scopes that walk; empty means "discover every header at the top level of
  every include dir", which is the right default only when the include dir is
  the API. Overrides `[wrap] headers`, which is the same setting from a
  manifest. Inert when `use_clang_jl = false`.
- `generate_tests`: Generate test file (default: false, TODO)
- `generate_docs`: Include comprehensive documentation (default: true)
- `blocking`: Where a graph's libraries collect what `[wrap] blocking` names, for
  the caller to check over all of them; without it this wrap checks its own.
- `lengths`: the same for `[wrap.lengths]`.
- `aot_compile`: The AOT stage, called as
  `aot_compile(config, library_path; needed_symbols) -> Bool`. Defaults to
  `ThunkBuilder.build_aot_thunks`; tests pass a stand-in.

# Returns
Path to generated Julia wrapper file
"""
function wrap_library(config::RepliBuildConfig, library_path::String;
                     headers::Vector{String}=String[],
                     generate_tests::Bool=false,
                     generate_docs::Bool=true,
                     aot_compile=nothing,
                     graph_imports=nothing,
                     blocking::Union{Nothing,_BlockingCalls}=nothing,
                     lengths::Union{Nothing,_Lengths}=nothing)

    # The two generators read C and C++ metadata, and take any language that
    # is not C for C++. A Rust project's metadata is another shape.
    config.rust === nothing ||
        error("wrap_library: $(config.project.name) is a [rust] project; the C and C++ generators " *
              "do not read its metadata")

    if !isfile(library_path)
        error("Library not found: $library_path")
    end

    # A [wrap.varargs] table is a human claim about upstream's variadic API that
    # no rebuild can re-derive. Enforce its `proven_at` pin HERE rather than at
    # config load: wrapping is the only stage that consumes those signatures, so
    # this is where a stale table turns into wrong wrappers.
    enforce_varargs_provenance(config)

    # Every type in the wrapper comes from the metadata `build` writes beside the
    # library. Without it this used to warn "Did you compile with -g flag?"
    # (RepliBuild always passes -g) and fall back to `wrap_basic`, whose output
    # `_assert_base_calls_qualified` refuses, so the fallback could not succeed.
    metadata_file = joinpath(dirname(library_path), "compilation_metadata.json")
    if !isfile(metadata_file)
        error("""
        No compilation_metadata.json next to $library_path.
        build() writes it beside the library, and wrap() takes every type from it.
        Run RepliBuild.build(toml) before wrap(); a build with the file missing
        is not skipped as cached.""")
    end

    return wrap_introspective(config, library_path, headers, generate_docs=generate_docs,
                              aot_compile=aot_compile, graph_imports=graph_imports, blocking=blocking, lengths=lengths)
end

# ThunkBuilder is loaded after Wrapper (it imports from it), so the default AOT
# stage is looked up when a wrap runs, the way Discovery reaches `build`.
_thunk_builder() = getfield(parentmodule(@__MODULE__), :ThunkBuilder)

"""
    _write_wrapper(output_file, wrapper_content, module_name) -> String

Guard, rotate, write. The single write path for every generated wrapper.

**Rotation.** A regenerated wrapper overwrites the only copy of what the
generator produced last time, and the `julia/` output directories are
gitignored — so before this existed there was no way to answer "what did this
change?" except moving the file aside by hand beforehand, which only works if
you already suspected something. Regenerating is the moment the previous
version becomes interesting, and also the moment it is destroyed.

So the prior generation is kept beside the new one as `<Module>.jl.prev` —
exactly one, never a growing pile. `.prev` does not end in `.jl`, so nothing
that scans for wrappers picks it up.

**Only rotated when the content actually differs**, ignoring the wrap-time
timestamp in the header. Re-wrapping with no source or generator change would
otherwise overwrite `.prev` with an effectively identical copy and destroy the
last real diff — the failure you notice only when you need it. And the
timestamp alone makes EVERY regeneration differ, so comparing raw bytes would
have rotated unconditionally and quietly made the feature useless: `.prev`
would always be the wrap from thirty seconds ago. `generated_at` in `METADATA`
is deliberately NOT normalized — it comes from the build, not the wrap, so a
change there is real news.

This is deliberately NOT version control. It answers one question — "what did
regenerating just change?" — which is the question a wrapper developer has
several times an hour, and which `LIBRARY_SHA` complements from the other side:
that names the library a wrapper was generated FROM, this holds what the
generator said about it last time.
"""
function _write_wrapper(output_file::AbstractString, wrapper_content::AbstractString,
                        module_name::AbstractString; imported::AbstractVector = String[])
    wrapper_content = OutputSets.with_key(wrapper_content, output_file)
    _assert_wrapper_loadable(wrapper_content, module_name; imported = imported)

    if isfile(output_file)
        previous = try
            read(output_file, String)
        catch
            nothing
        end
        if previous !== nothing && _wrapper_differs(previous, wrapper_content)
            prev_file = output_file * ".prev"
            try
                # cp, not mv: the current wrapper stays valid on disk until the
                # new one has been written over it.
                cp(output_file, prev_file; force = true)
                @info "wrap: previous generation kept at $(basename(prev_file)) " *
                      "(diff it against $(basename(output_file)) to see what regenerating changed)"
            catch e
                # Losing the backup must never lose the wrap.
                @warn "wrap: could not keep the previous wrapper generation" path=prev_file exception=e
            end
        end
    end

    write(output_file, wrapper_content)
    return output_file
end

# The header carries the wrap-time clock, which changes on every run and means
# nothing. Comparing raw bytes would rotate `.prev` unconditionally and leave it
# holding the wrap from moments ago instead of the last generation that differed.
_normalize_wrapper(s::AbstractString) =
    replace(s, r"^# Generated: .*$"m => "# Generated: <n>")

_wrapper_differs(a::AbstractString, b::AbstractString) =
    _normalize_wrapper(a) != _normalize_wrapper(b)

"""
    _assert_wrapper_loadable(wrapper_content, module_name)

Refuse to write a wrapper that would raise `UndefVarError` at include time.

This is the worst failure the pipeline can produce: not a degraded function or
a wrong value, but every function in the module gone at once, reported as an
error naming a type the user never mentioned. miniaudio hit it live on
2026-08-02 — `ma_fopen(FILE**, …)` put `Ptr{Ptr{_IO_FILE}}` in a ccall
signature while `_IO_FILE`, being on `_INTERNAL_TYPE_BLOCKLIST`, was never
declared; all 1178 functions were dead on one missing declaration.

Deliberately checks the generated TEXT rather than the generator's own record
of what it defined. The bug was precisely that those two disagreed, so a guard
built on the same bookkeeping would have agreed with the bug.
"""
function _assert_wrapper_loadable(wrapper_content::AbstractString, module_name::AbstractString;
                                  imported::AbstractVector = String[])
    _assert_wrapper_parses(wrapper_content, module_name)
    _assert_no_imported_redefinition(wrapper_content, module_name, imported)
    _assert_base_calls_qualified(wrapper_content, module_name)
    _assert_exports_defined(wrapper_content, module_name)
    _assert_no_duplicate_toplevel_names(wrapper_content, module_name)
    _assert_no_duplicate_methods(wrapper_content, module_name)
    _assert_types_defined_before_use(wrapper_content, module_name)
    _assert_no_wide_readers(wrapper_content, module_name)
    _assert_cstring_policy(wrapper_content, module_name)
    _assert_no_shadowed_ccall_types(wrapper_content, module_name)
    _assert_no_any_ccall_return(wrapper_content, module_name)
    _assert_no_any_ccall_argument(wrapper_content, module_name)

    undefined_types = _undefined_ccall_types(wrapper_content)
    isempty(undefined_types) && return nothing

    detail = join(("  $t  — used by $fn" for (t, fn) in undefined_types), "\n")
    error("""
    Refusing to write wrapper '$module_name': $(length(undefined_types)) type(s) \
    appear in foreign-call signatures but are never declared by the module. \
    Writing it would produce a file that raises UndefVarError at include time, \
    disabling every function in it.

    $detail

    A type reaches this state when a signature uses it but the struct emitters \
    skip it — typically a system type on _INTERNAL_TYPE_BLOCKLIST (e.g. _IO_FILE \
    behind a `FILE*` parameter). Fix by degrading the use to Ptr{Cvoid}, which is \
    ABI-identical, via _resolve_forward_ptr — not by widening the blocklist, \
    which suppresses declarations without suppressing uses and is what caused \
    this in the first place.
    """)
end

"""
    _assert_no_shadowed_ccall_types(wrapper_content, module_name)

Refuse a wrapper where a PARAMETER shadows a type named in its own ccall tuple.

Sibling of `_undefined_ccall_types`, and the same catastrophe from the other
direction: there the name resolves to nothing, here it resolves to the *wrong
thing* — a local. `ccall` evaluates its argument tuple eagerly at method
definition, so either way the module dies at include and takes every function
with it. That symmetry is why this belongs beside it rather than in a generator.

The C idiom is `struct bufq *bufq`, a parameter named after its own type, which
libcurl uses 26 times across 5 types. `_undefined_ccall_types` cannot see it:
`bufq` IS declared by the module, so nothing is undefined — it is merely
unreachable from inside that one function.

Checked on the emitted TEXT, like its sibling, because the bug is precisely the
generator's bookkeeping disagreeing with what it wrote.
"""
function _assert_no_shadowed_ccall_types(wrapper_content::AbstractString,
                                         module_name::AbstractString)
    offenders = Tuple{String,String}[]   # (function, shadowed type)

    # Split into function blocks FIRST, then match inside each one.
    #
    # This was a single regex spanning the whole file, which needed
    # `(?:(?!^function )[\s\S])*?` to stop at the next definition — a negative
    # lookahead evaluated at every character of every body. A function with no
    # `ccall` makes that scan run all the way to the next `function` and
    # backtrack, and a Tier-2 wrapper is mostly such functions. llamacpp
    # (3686 functions, 3.1 MB) exhausted PCRE outright:
    # `PCRE.exec error: JIT stack limit reached`, refusing to wrap at all.
    #
    # Splitting on the anchor is linear and bounds every subsequent match to one
    # body, so cost grows with the wrapper instead of with the wrapper squared.
    heads  = collect(eachmatch(r"^function ([A-Za-z_]\w*)\(([^)]*)\)"m, wrapper_content))
    isempty(heads) && return nothing
    # `ccall((:sym, LIB), R, (types,), args)` — the argument-type tuple.
    ccall_pat = r"ccall\(\([^)]*\),\s*[^,]+,\s*\(([^)]*)\)"

    for (i, h) in enumerate(heads)
        stop = i < length(heads) ? prevind(wrapper_content, heads[i+1].offset) :
                                   lastindex(wrapper_content)
        body = SubString(wrapper_content, h.offset, stop)
        cm = match(ccall_pat, body)
        cm === nothing && continue
        fn, params, types = h.captures[1], h.captures[2], cm.captures[1]
        pnames = Set{String}()
        for p in _split_toplevel_commas(params)
            nm = strip(first(split(p, "::"; limit = 2)))
            isempty(nm) || push!(pnames, String(nm))
        end
        isempty(pnames) && continue
        for tm in eachmatch(r"[A-Za-z_][A-Za-z0-9_]*", types)
            t = String(tm.match)
            t in pnames && push!(offenders, (String(fn), t))
        end
    end
    isempty(offenders) && return nothing

    uniq = unique(offenders)
    detail = join(("  $t  — shadowed by the parameter of $fn" for (fn, t) in first(uniq, 20)), "\n")
    more = length(uniq) > 20 ? "\n  … (+$(length(uniq) - 20) more)" : ""
    error("""
    Refusing to write wrapper '$module_name': $(length(uniq)) ccall argument type(s) \
    are shadowed by a parameter of the same name. `ccall` resolves its argument \
    tuple eagerly at method definition, so Julia rejects the method with "could not \
    evaluate ccall argument type (it might depend on a local variable)" and the \
    whole module dies at include.

    $detail$more

    This is the `struct foo *foo` idiom — a C parameter named after its own type. \
    Fix by renaming the PARAMETER at the emission site (the type name must survive; \
    it is a module binding the ccall tuple has to reach), not by renaming the type.
    """)
end

"""
    _assert_no_any_ccall_return(wrapper_content, module_name)

Refuse a wrapper that declares a foreign call's return type as `Any`.

Unlike the two guards above this one is not about resolution — `Any` resolves
fine. It is about MEANING: in a foreign call `Any` declares that the callee
returns a `jl_value_t*`, so Julia takes whatever integer came back and treats
it as a pointer to a Julia object. The crash lands inside method dispatch on a
LATER call, with a stack that names neither the wrapper nor the library.

`Any` reaches a return position when the type mapper could not name the type.
That is a fine signal internally — the C emission loop uses `julia_return_type
== "Any"` as its struct-return branch — but it must never survive into emitted
text. libcurl shipped 18: every `curl_easy_setopt` / `curl_multi_setopt` /
`curl_share_setopt` / `curl_easy_getinfo` overload, the whole configuration API,
each one a segfault on first call.

Checked on the emitted text, and deliberately NOT on `::Any` in a Julia
signature — `f(x::Any)` is ordinary and correct. Only the foreign-call return
position is wrong.
"""
function _assert_no_any_ccall_return(wrapper_content::AbstractString,
                                     module_name::AbstractString)
    offenders = Tuple{String,String}[]
    fnames = [(m.offset, String(m.captures[1]))
              for m in eachmatch(r"^\s*function\s+([A-Za-z_][A-Za-z0-9_!]*)"m, wrapper_content)]
    enclosing(pos) = begin
        best = "<module scope>"
        for (o, n) in fnames; o < pos ? (best = n) : break; end
        best
    end
    # @ccall form: `@ccall LIB.var"sym"(…)::Any`
    for m in eachmatch(r"@ccall\s+(?:gc_safe = true\s+)?[A-Za-z_][\w.]*\.var\"[^\"]*\"\([^)]*\)::Any\b", wrapper_content)
        push!(offenders, (enclosing(m.offset), "@ccall"))
    end
    # classic form: `ccall((:sym, LIB), Any, (…), …)`
    for m in eachmatch(r"ccall\(\([^)]*\)\s*,\s*Any\s*,", wrapper_content)
        push!(offenders, (enclosing(m.offset), "ccall"))
    end
    isempty(offenders) && return nothing

    uniq = unique(offenders)
    detail = join(("  $fn  ($form)" for (fn, form) in first(uniq, 20)), "\n")
    more = length(uniq) > 20 ? "\n  … (+$(length(uniq) - 20) more)" : ""
    error("""
    Refusing to write wrapper '$module_name': $(length(uniq)) foreign call(s) declare \
    their RETURN type as `Any`. That tells Julia the callee returns a jl_value_t*, so \
    the returned value is dereferenced as a Julia object — a segfault inside dispatch, \
    far from the call site.

    $detail$more

    `Any` in a return position means the type mapper could not name the type. Resolve \
    it to the real one (an enum's name usually sits in the metadata's `c_type`), or \
    degrade to `Cvoid` — discarding a value is recoverable, corrupting one is not.
    """)
end

"""
    _any_foreign_call_arguments(wrapper_content) -> Vector{Tuple{String,String}}

Every foreign call in the wrapper that declares an ARGUMENT as `Any`, as
`(enclosing function, call form)` pairs. Walks the parsed AST, not the text: the
return type in front of the argument tuple can itself contain commas
(`NTuple{2, UInt64}`), which is where a text pattern stops matching.

The three eager forms the generators emit:

  * `ccall((:sym, LIB), R, (A, B), …)`
  * `@ccall LIB.var"sym"(a::A, b::B; va::V)::R` — the fixed arguments and the
    variadic ones after `;` alike
  * `Base.llvmcall((ir, "sym"), R, Tuple{A, B}, …)` — Tier 1 slices
"""
function _any_foreign_call_arguments(wrapper_content::AbstractString)
    offenders = Tuple{String,String}[]
    parsed = try
        Meta.parseall(wrapper_content)
    catch
        return offenders            # _assert_wrapper_parses owns syntax errors
    end

    is_any(t) = t === :Any || (t isa Expr && t.head === :. && t.args[end] == QuoteNode(:Any))

    fname(sig) = sig isa Expr && sig.head === :call ? string(sig.args[1]) :
                 sig isa Expr && sig.head === :(::) ? fname(sig.args[1]) :
                 sig isa Expr && sig.head === :where ? fname(sig.args[1]) : "<anonymous>"

    function walk(x, fn)
        x isa Expr || return
        if x.head === :function && !isempty(x.args)
            fn = fname(x.args[1])
        elseif x.head === :call && !isempty(x.args)
            callee = x.args[1]
            if callee === :ccall && length(x.args) >= 4 &&
               x.args[4] isa Expr && x.args[4].head === :tuple &&
               any(is_any, x.args[4].args)
                push!(offenders, (fn, "ccall"))
            elseif (callee === :llvmcall ||
                    (callee isa Expr && callee.head === :. && callee.args[end] == QuoteNode(:llvmcall))) &&
                   length(x.args) >= 4 && x.args[4] isa Expr && x.args[4].head === :curly &&
                   any(is_any, x.args[4].args[2:end])
                push!(offenders, (fn, "llvmcall"))
            end
        elseif x.head === :macrocall && x.args[1] === Symbol("@ccall")
            call = x.args[end]
            call isa Expr && call.head === :(::) && (call = call.args[1])
            if call isa Expr && call.head === :call
                # The fixed arguments and the variadic ones (after `;`, an
                # Expr(:parameters)) alike. The variadic types are the recipe's
                # own `[wrap.varargs]` lines, and `_validate_vararg_type` refuses
                # `Any` there since 2026-12-06: it used to be allowed, and Hub
                # lua's `lua_pushfstring_Any(L, "%p", Ptr{Cvoid}(0x1234))`
                # printed the address of the box, never 0x1234. No exemption
                # is left: an `Any` here is a bug wherever it came from.
                args = Any[]
                for a in call.args[2:end]
                    if a isa Expr && a.head === :parameters
                        append!(args, a.args)
                    else
                        push!(args, a)
                    end
                end
                any(a -> a isa Expr && a.head === :(::) && is_any(a.args[end]), args) &&
                    push!(offenders, (fn, "@ccall"))
            end
        end
        for a in x.args
            walk(a, fn)
        end
    end

    walk(parsed, "<module scope>")
    return unique(offenders)
end

"""
    _assert_no_any_ccall_argument(wrapper_content, module_name)

Refuse a wrapper that declares a foreign-call ARGUMENT as `Any`.

The sibling of `_assert_no_any_ccall_return`, and it guards the same meaning
from the other side. In a foreign-call argument position `Any` does not mean
"whatever the caller passes" — it means "pass the Julia object itself", a
`jl_value_t*`. A `Ptr{Cint}` argument arrives boxed and a `Vector{Cint}` arrives
as its array header, so the callee reads Julia's object layout as C data. The
call completes and returns a plausible, wrong answer.

`Any` reaches an argument tuple when a parameter's DWARF type did not resolve
(`c_type` "unknown"). The type that shipped it was `restrict`: its DIE was
unmodelled, so every `T *restrict` parameter mapped to `Any` — cglm had 58, each
returning garbage on Tier 3 and raising `Malformed llvmcall` on Tier 1. The
parser now resolves through that DIE, but "a parameter type the parser cannot
see" is a class, not an instance, and this is the check that keeps the next
member of it loud.

`::Any` in a JULIA signature stays legal and is not inspected — the generators
emit it for every parameter they convert inside the body.
"""
function _assert_no_any_ccall_argument(wrapper_content::AbstractString,
                                       module_name::AbstractString)
    offenders = _any_foreign_call_arguments(wrapper_content)
    isempty(offenders) && return nothing
    detail = join(("  $fn  ($form)" for (fn, form) in first(offenders, 20)), "\n")
    more = length(offenders) > 20 ? "\n  … (+$(length(offenders) - 20) more)" : ""
    error("""
    Refusing to write wrapper '$module_name': $(length(offenders)) foreign call(s) declare \
    an ARGUMENT as `Any`. That passes the Julia object itself (a jl_value_t*) where C \
    expects a value or pointer, so the callee reads Julia's object layout as its data — \
    a plausible wrong answer, not a crash.

    $detail$more

    `Any` there means a parameter's type did not resolve: look for `c_type` "unknown" \
    on these functions in compilation_metadata.json, which names a DWARF type the \
    parser does not model yet. Teach the parser that type, or keep the function out \
    of the wrapper with `[wrap] exclude_symbols` until it can.
    """)
end

# A foreign call whose RETURN type is Cstring, in any of the shapes the
# generators emit: plain ccall, the AOT-thunk ccall, the variadic `@ccall`
# semicolon form, JIT dispatch, and a Tier-1 sliced llvmcall.
#
# Every pattern is anchored on the RETURN position, and both anchors were
# earned. `[wrap.cstring_owned]`'s own free call
# (`ccall((:free, LIBRARY_PATH), Cvoid, (Cstring,), ptr)`) names Cstring in an
# argument tuple; and a variadic overload taking a string
# (`@ccall LIB.var"b2Log"(fmt::Cstring; va_1::Cstring)::Cvoid`) names it in an
# argument ANNOTATION — an unanchored `::Cstring` flagged all four of box2d's
# b2Log/b2Dump overloads, which return void.
const _RAW_CSTRING_CALL = (
    r"ccall\(\(:[^)]*\)\s*,\s*Cstring\b",          # ccall((:sym, LIB), Cstring, …)
    r"@ccall\s.*\)::Cstring\s*$",                   # @ccall LIB.var"sym"(…;…)::Cstring
    r"invoke\(\"[^\"]*\"\s*,\s*Cstring\b",          # JITManager.invoke("…", Cstring, …)
    r"llvmcall\(\([^)]*\)\s*,\s*Cstring\b",         # Base.llvmcall((ir, "sym"), Cstring, …)
)

"""
    _assert_cstring_policy(wrapper_content, module_name)

Refuse to write a wrapper in which a `char*` return escapes as a bare `Cstring`.

Every `char*`-returning function must be presented one of exactly two ways: the
policy wrapper (`::Union{String,Nothing}` — NULL is a value, the buffer is
copied, and a `[wrap.cstring_owned]` deallocator runs), or its raw `<name>_ptr`
sibling, which is *named* for the fact that it hands back an unmanaged pointer.
Anything else is the caller receiving a pointer they did not ask for, with no
NULL check and no free.

**This guard exists because the tier decided the presentation.** The C++
generator's MLIR-dispatch branch `continue`s past the ccall path, and the
`Cstring` policy lived only on that path — so 77 functions across five Hub
packages (imgui 31, tinyxml2 22, pugixml 14, llamacpp 9, hello_world 1) returned
a raw pointer with no `_ptr` sibling, and any `cstring_owned` declaration on one
of them was **silently ignored**, which is the leak version of the same bug.
Found 2026-08-12 from a user calling `hello_message()` and getting
`Cstring(0x7fb608c37000)` back.

Checks the emitted TEXT, like its siblings: the defect was a code path that
never consulted the policy, so a guard built on the generator's own bookkeeping
would have agreed with it. Negative-checkable — run it over any pre-fix C++
wrapper and it names every offender.
"""
function _assert_cstring_policy(wrapper_content::AbstractString, module_name::AbstractString)
    offenders = String[]
    current = ""
    policy_typed = false

    for line in eachsplit(wrapper_content, '\n')
        m = match(r"^function\s+([A-Za-z_][A-Za-z0-9_!]*)\s*\(", line)
        if m !== nothing
            current = String(m.captures[1])
            # The annotation can only be on the signature line the generators
            # emit; a `_ptr` sibling is exempt by name, which is the contract.
            policy_typed = occursin("::Union{String,Nothing}", line) || endswith(current, "_ptr")
            continue
        end
        isempty(current) && continue
        line == "end" && (current = ""; continue)
        policy_typed && continue
        if any(p -> occursin(p, line), _RAW_CSTRING_CALL)
            current in offenders || push!(offenders, current)
        end
    end

    isempty(offenders) && return nothing

    shown = join(("  " * f for f in first(offenders, 20)), "\n")
    more = length(offenders) > 20 ? "\n  … and $(length(offenders) - 20) more" : ""
    error("""
    Refusing to write wrapper '$module_name': $(length(offenders)) function(s) return \
    a raw `Cstring` without the char* return policy and without being a `_ptr` variant.

    $shown$more

    A char* return must be emitted through _cstring_wrapper_pair (Wrapper/Utils/CStrings.jl), \
    which produces the `::Union{String,Nothing}` wrapper AND the raw `<name>_ptr` \
    sibling from one derivation. Reaching this state means an emission path built \
    the call itself and skipped that helper — the dispatch tier decides how a \
    function is CALLED, never how its result is presented. Note a bare Cstring also \
    silently discards any `[wrap.cstring_owned]` deallocator declared for it.
    """)
end

# Base functions the generated code calls on its own behalf, whose names a C
# library is free to take. Anything here MUST be emitted `Base.`-qualified.
const _MUST_QUALIFY_IN_WRAPPER = ("error",)

"""
    _assert_base_calls_qualified(wrapper_content, module_name)

Refuse to write a wrapper that calls one of `_MUST_QUALIFY_IN_WRAPPER`
unqualified.

A generated module is a namespace the LIBRARY populates, so any bare Base name
the generator relies on is one C symbol away from meaning something else. Found
live on llama.cpp: libstdc++'s `std::codecvt_base::result` has an enum member
named `error`, so `@enum result::Cuint begin … error = 2 … end` rebound `error`
for the whole module and every failure path in the wrapper — including the
long-standing `getproperty` "no field" branch — raised
`MethodError: objects of type result are not callable` instead of its message.

The check is on the emitted TEXT, not on a list of names the generator believes
it avoided, for the same reason `_assert_wrapper_loadable` is: a guard sharing
the bug's bookkeeping agrees with the bug. Refusing to emit the library's own
`error = 2` is not an option — that is real API surface; qualifying our own
calls is.
"""
function _assert_base_calls_qualified(wrapper_content::AbstractString, module_name::AbstractString)
    offenders = String[]
    for name in _MUST_QUALIFY_IN_WRAPPER
        # A call position not already qualified (`Base.error(`), not part of a
        # longer identifier (`_error(`, `error_code(`), and not a macro (`@error`).
        # Matched on a STRING-LITERAL first argument, which is what distinguishes
        # the generator's own diagnostics from the library's. A library is
        # entitled to own the name: cJSON has a `struct error`, so its wrapper
        # legitimately emits `struct error`, a zero-arg `function error()`, and
        # `return error(Ptr{UInt8}())` inside it — all correct, none of them a
        # call the generator made on its own behalf. Requiring the argument to
        # be a literal separates the two with no false positives, and every
        # emission site the generator has passes one.
        pat = Regex("(?<![\\w.@])" * name * "\\s*\\(\\s*\"")
        for (i, line) in enumerate(eachsplit(wrapper_content, '\n'))
            s = strip(line)
            startswith(s, "#") && continue     # comment
            occursin(pat, line) && push!(offenders, "  line $i: $s")
        end
    end
    isempty(offenders) && return nothing
    shown = join(first(offenders, 10), "\n")
    more = length(offenders) > 10 ? "\n  … and $(length(offenders) - 10) more" : ""
    error("""
    Refusing to write wrapper '$module_name': $(length(offenders)) unqualified call(s) \
    to $(join(("`" * n * "`" for n in _MUST_QUALIFY_IN_WRAPPER), ", ")) in generated code.

    $shown$more

    The module's namespace belongs to the library, so a bare Base name can be \
    rebound by any C symbol or enum member that happens to share it. Emit \
    `Base.<name>(...)` instead.
    """)
end

"""
    _assert_exports_defined(wrapper_content, module_name)

Refuse to write a wrapper whose `export` line names a binding the module never
makes.

Julia does not validate export targets at load, so this costs nothing until
something walks `names(Mod)` — and then it is an `UndefVarError` on a name the
module itself advertised. REPL tab-completion is the shortest path to it: type
`get_Val<TAB>` against the lua wrapper and Julia suggests `get_Value_gc`,
which does not exist. Doc generators and introspection passes hit it on their
first iteration.

Measured across the Hub the day this guard was written: **102 undefined
exports in 5 of 18 packages** — sqlite 64, llamacpp 22, lua 12, miniaudio 2,
zlib 2 — from two derivations that had drifted from the definitions:

  - union accessors screened OUT of the definitions (`defined_struct_names`)
    but still pushed onto the export list
  - enum members exported under the raw C spelling while `@enum` binds the
    sanitized one: `__RLIMIT_NICE`/`_RLIMIT_NICE` (leading underscores
    collapsed), `ma_dr_wav__metadata_…` (interior), zlib's `COPY_`/`COPY`
    (trailing rstrip) — three transforms, one class

`_export_statement` now filters against the emitted body, so this should never
fire from that path. It exists for the paths that do not go through it and for
the next derivation that drifts — the same reason `_assert_wrapper_loadable`
reads the emitted TEXT rather than the generator's record of what it defined.
A guard sharing the bug's bookkeeping agrees with the bug.
"""
function _assert_exports_defined(wrapper_content::AbstractString, module_name::AbstractString)
    exported = _exported_names(wrapper_content)
    isempty(exported) && return nothing

    defined = _defined_names(wrapper_content)
    # An empty set means the body did not parse — `_assert_wrapper_parses` runs
    # first and owns that diagnosis, so do not pile a bogus 100%-undefined
    # report on top of it.
    isempty(defined) && return nothing

    missing_names = sort!(filter(n -> !(n in defined), exported))
    isempty(missing_names) && return nothing

    shown = join(("  " * n for n in first(missing_names, 15)), "\n")
    more = length(missing_names) > 15 ? "\n  … and $(length(missing_names) - 15) more" : ""
    error("""
    Refusing to write wrapper '$module_name': $(length(missing_names)) exported \
    name(s) are never defined by the module.

    $shown$more

    `using` this module would succeed and then hand the caller names that raise \
    UndefVarError — including through tab-completion, which reads the export \
    list. Fix by deriving the export list from what was EMITTED rather than from \
    the candidate set (see `_export_statement`), not by defining the missing \
    names: they are usually screened out on purpose, or bound under a different \
    spelling because the definition path sanitizes and the export path does not.
    """)
end

"""
    _assert_no_duplicate_toplevel_names(wrapper_content, module_name)

Refuse to write a wrapper that binds one top-level name twice.

Julia 1.12+ lets a module redefine a binding silently: `struct object` after
`@enum kind … object = 7 …` replaces the enumerator, and `const x = 1` twice
keeps the second. The module parses, loads and passes any test that never
reaches the first binding. Boost.JSON's `enum class kind { …, string, array,
object }` is followed by the records `string`, `array` and `object`, so
`BoostJson.object` was the struct and `kind::object` was reachable only as
`kind(7)`; `kind::null` and `literals::null` rebound each other the same way
(2026-11-01). `_render_enum_chunks` now prefixes a colliding enumerator with
its enum's name; this is the check that the rule, and every other emitter,
left no name bound twice.

What counts: two definitions of a name are fine when they are all methods
(`function f` twice is an overload set) or one type plus methods (`struct T`
and `function T()` is a constructor). Anything else bound twice — two types,
two constants, a constant or an enumerator beside anything — is one binding
replacing another, and is refused with the line of each.

Checked on the emitted TEXT (`_defined_bindings`), like its siblings: the
bug is the generator's bookkeeping disagreeing with what it wrote, so a guard
built on that bookkeeping would agree with the bug. An unparseable body is
left to `_assert_wrapper_parses`, which runs first.
"""
function _assert_no_duplicate_toplevel_names(wrapper_content::AbstractString,
                                             module_name::AbstractString)
    by_name = Dict{String,Vector{Tuple{Symbol,Int}}}()
    for (n, kind, line) in _defined_bindings(wrapper_content)
        push!(get!(by_name, n, Tuple{Symbol,Int}[]), (kind, line))
    end
    isempty(by_name) && return nothing

    offenders = String[]
    for n in sort!(collect(keys(by_name)))
        defs = by_name[n]
        length(defs) > 1 || continue
        n_methods = count(d -> d[1] === :function, defs)
        n_types   = count(d -> d[1] in (:struct, :type, :enum), defs)
        # Methods overload; one type takes constructors. Nothing else coexists.
        (n_types <= 1 && n_methods + n_types == length(defs)) && continue
        push!(offenders, "  `$n`: " * join(("$(d[1]) at line $(d[2])" for d in defs), ", "))
    end
    isempty(offenders) && return nothing

    shown = join(first(offenders, 15), "\n")
    more = length(offenders) > 15 ? "\n  … and $(length(offenders) - 15) more" : ""
    error("""
    Refusing to write wrapper '$module_name': $(length(offenders)) top-level \
    name(s) are bound more than once.

    $shown$more

    Julia 1.12+ accepts the redefinition silently, so the module would load with \
    the LAST binding and the earlier one unreachable: a struct named after an \
    enumerator replaces it, and a second constant replaces the first. An \
    enumerator that collides is renamed `<enum>_<name>` by `_render_enum_chunks`; \
    a collision from any other emitter is a generator bug — give the later \
    binding a name of its own, never a second definition.
    """)
end

"""
    _method_definitions(wrapper_content) -> Vector{Tuple{String,Int}}

Every method the module text defines, as `(signature, line)`: top-level
`function` and short-form definitions, a docstring's and a macro's included,
and a struct's inner constructors, keyed by the struct's name like an outer
one. The signature is the name as written and each positional argument's type
(`Any` for an untyped one), every C alias spelled as the type it names on this
host (`_concrete_sig_type`, as `_method_sig_keys` keys), then the `where`
clauses as written; keyword arguments do not dispatch. A definition with
optional positional arguments defines one method per arity, and each is
listed. Nothing under an `if`, a `let` or a function body is read: those
definitions are conditional or local.
"""
function _method_definitions(wrapper_content::AbstractString)::Vector{Tuple{String,Int}}
    out = Tuple{String,Int}[]
    ex = try
        Meta.parseall(wrapper_content)
    catch
        return out
    end
    line = Ref(0)
    argtype(a) = a isa Expr && a.head === :(::) ?
        _concrete_sig_type(string(a.args[end])) : "Any"
    function signature!(sig, where_txt, struct_name)
        sig isa Expr || return
        if sig.head === :where
            return signature!(sig.args[1], where_txt * " where {" * join(string.(sig.args[2:end]), ", ") * "}",
                              struct_name)
        end
        sig.head === :(::) && length(sig.args) == 2 && sig.args[1] isa Expr && sig.args[1].head === :call &&
            return signature!(sig.args[1], where_txt, struct_name)
        sig.head === :call || return
        name = string(sig.args[1])
        req = String[]
        opt = String[]
        for a in sig.args[2:end]
            a isa Expr && a.head === :parameters && continue           # keywords
            if a isa Expr && a.head === :kw
                push!(opt, argtype(a.args[1]))
            elseif a isa Expr && a.head === :...
                push!(isempty(opt) ? req : opt, "Vararg{" * argtype(a.args[1]) * "}")
            else
                push!(isempty(opt) ? req : opt, argtype(a))
            end
        end
        for k in 0:length(opt)
            push!(out, (string(name, "(", join(vcat(req, opt[1:k]), ","), ")", where_txt), line[]))
        end
    end
    function definition!(x, struct_name)
        x isa LineNumberNode && (line[] = x.line; return)
        x isa Expr || return
        h = x.head
        if h === :function && !isempty(x.args)
            signature!(x.args[1], "", struct_name)
        elseif h === :(=) && _is_method_target(x.args[1])
            signature!(x.args[1], "", struct_name)
        elseif h === :macrocall && !(length(x.args) >= 1 && x.args[1] === Symbol("@enum"))
            foreach(a -> definition!(a, struct_name), x.args)
        elseif h in (:toplevel, :module, :block) && struct_name === nothing
            foreach(a -> definition!(a, nothing), x.args)
        elseif h === :struct && struct_name === nothing
            head = x.args[2]
            head isa Expr && head.head === :(<:) && (head = head.args[1])
            for f in x.args[3].args
                definition!(f, string(head))
            end
        end
    end
    definition!(ex, nothing)
    return out
end

"""
    _assert_no_duplicate_methods(wrapper_content, module_name)

Refuse a wrapper that defines one method twice: one name, one dispatch
signature (`_method_definitions`). Included as a file, Julia replaces the
first definition with the second and says nothing, so whatever the first
called is unreachable; inside a precompiled package it refuses the overwrite
("Method overwriting is not permitted during Module precompilation") and the
package does not load. Found on a factory class whose two factories took one
`int` each: `Animal(legs::Cint)` and `Animal(half::Cint)` were one method,
and the second factory made every `Animal` (2026-11-18). Free functions are
deduplicated before this (`_dedup_method_chunks`), so a hit here is an
emitter that keyed a signature by its text, parameter names included.
"""
function _assert_no_duplicate_methods(wrapper_content::AbstractString, module_name::AbstractString)
    lines = Dict{String,Vector{Int}}()
    for (sig, line) in _method_definitions(wrapper_content)
        push!(get!(lines, sig, Int[]), line)
    end
    offenders = ["  `$sig` at lines " * join(lines[sig], ", ")
                 for sig in sort!(collect(keys(lines))) if length(lines[sig]) > 1]
    isempty(offenders) && return nothing
    shown = join(first(offenders, 15), "\n")
    more = length(offenders) > 15 ? "\n  … and $(length(offenders) - 15) more" : ""
    error("""
    Refusing to write wrapper '$module_name': $(length(offenders)) method \
    signature(s) are defined more than once.

    $shown$more

    The later definition replaces the earlier one silently when the file is \
    included, and a precompiled package refuses to load. Key the emitter's dedup \
    on the dispatch signature, and when two different functions share one, give \
    each a signature of its own (see `_factory_ctor_plan`), never a silent pick.
    """)
end

"""
    _assert_types_defined_before_use(wrapper_content, module_name)

Refuse a wrapper that names a type in an eagerly evaluated position before
the module defines it.

Julia evaluates a struct's field types and type-parameter bounds when the
struct is defined, and a method's argument types (an inner constructor's too)
when the method is defined. A name the module binds only further down is an
`UndefVarError` at include, and the whole module is gone. Found on a record
holding a pointer to a factory class: `struct Cage { Animal *pet; }` emitted
`pet::Ptr{Animal}` above the factory struct `Animal` (2026-11-18).

Only that class is refused: a name in such a position that the module binds
LATER and not before. A name the module never binds is left alone (it comes
from Base, Core or an imported module, or `_assert_wrapper_loadable`'s ccall
check owns it), and so are bodies and return types, which run at call time.
A struct may name itself, and a `where` or struct type parameter is local.
Read off the parsed TEXT, like the other guards.
"""
function _assert_types_defined_before_use(wrapper_content::AbstractString, module_name::AbstractString)
    ex = try
        Meta.parseall(wrapper_content)
    catch
        return nothing                      # `_assert_wrapper_parses` owns this
    end
    all_names = Set{Symbol}(Symbol(n) for (n, _, _) in _defined_bindings(wrapper_content))
    defined = Set{Symbol}()
    offenders = String[]
    line = Ref(0)

    # Every name a type expression evaluates, but a qualified one only by its root.
    function names_in!(acc, t, locals)
        if t isa Symbol
            t in locals || push!(acc, t)
        elseif t isa Expr
            if t.head === :.
                names_in!(acc, t.args[1], locals)
            else
                foreach(a -> names_in!(acc, a, locals), t.args)
            end
        end
        return acc
    end
    function check!(t, locals, what)
        for s in names_in!(Symbol[], t, locals)
            (s in defined || !(s in all_names)) && continue
            push!(offenders, "  line $(line[]): `$s` in $what, defined further down")
        end
    end
    # `T`, `T <: B`: the parameter is local, its bound is evaluated.
    function type_param!(locals, p)
        if p isa Symbol
            push!(locals, p)
        elseif p isa Expr && p.head in (:(<:), :(>:)) && p.args[1] isa Symbol
            push!(locals, p.args[1])
            check!(p.args[2], locals, "a type parameter's bound")
        end
    end
    function signature!(sig, locals, what)
        sig isa Expr || return
        if sig.head === :where
            locals = copy(locals)
            foreach(p -> type_param!(locals, p), sig.args[2:end])
            return signature!(sig.args[1], locals, what)
        end
        sig.head === :(::) && length(sig.args) == 2 && sig.args[1] isa Expr && sig.args[1].head === :call &&
            return signature!(sig.args[1], locals, what)      # `f(x)::R`: R runs at call time
        sig.head === :call || return
        for a in sig.args[2:end]
            argument!(a, locals, what)
        end
    end
    function argument!(a, locals, what)
        a isa Expr || return
        if a.head === :(::)
            check!(a.args[end], locals, what)
        elseif a.head in (:kw, :..., :parameters)
            foreach(x -> argument!(x, locals, what), a.args)
        end
    end
    function method!(x, locals)
        x isa Expr || return
        if x.head === :function && !isempty(x.args)
            signature!(x.args[1], locals, "a method signature")
        elseif x.head === :(=) && _is_method_target(x.args[1])
            signature!(x.args[1], locals, "a method signature")
        elseif x.head === :macrocall
            foreach(a -> method!(a, locals), x.args)
        end
    end
    function statement!(x)
        x isa LineNumberNode && (line[] = x.line; return)
        x isa Expr || return
        h = x.head
        if h in (:toplevel, :module, :block)
            foreach(statement!, x.args)
            return
        elseif h === :macrocall && !(length(x.args) >= 1 && x.args[1] === Symbol("@enum"))
            foreach(statement!, x.args)
            return
        elseif h === :struct
            locals = Set{Symbol}()
            head = x.args[2]
            head isa Expr && head.head === :(<:) && (check!(head.args[2], locals, "a supertype"); head = head.args[1])
            if head isa Expr && head.head === :curly
                foreach(p -> type_param!(locals, p), head.args[2:end])
                head = head.args[1]
            end
            head isa Symbol && push!(defined, head)       # a struct may name itself
            for f in x.args[3].args
                f isa LineNumberNode && (line[] = f.line; continue)
                g = f isa Expr && f.head === :const ? f.args[1] : f
                if g isa Expr && g.head === :(::) && length(g.args) == 2 && g.args[1] isa Symbol
                    check!(g.args[2], locals, "a field of `$(head)`")
                else
                    method!(g, locals)
                end
            end
        elseif h in (:function, :(=), :macrocall)
            method!(x, Set{Symbol}())
        end
        tmp = Tuple{String,Symbol,Int}[]
        _collect_defined!(tmp, x, 0, false)
        for (n, _, _) in tmp
            push!(defined, Symbol(n))
        end
    end
    statement!(ex)

    isempty(offenders) && return nothing
    shown = join(first(offenders, 15), "\n")
    more = length(offenders) > 15 ? "\n  … and $(length(offenders) - 15) more" : ""
    error("""
    Refusing to write wrapper '$module_name': $(length(offenders)) type name(s) are \
    used where Julia evaluates them at definition, above the module's definition \
    of them.

    $shown$more

    A field type, a type parameter's bound and a method's argument types are \
    resolved when the struct or method is defined, so including the module would \
    raise UndefVarError and take every function with it. Emit the definition \
    first; a type whose constructors need later types can be defined apart from \
    them (see `_idiomatic_early_type`).
    """)
end

"""
    _assert_wrapper_parses(wrapper_content, module_name)

Refuse to write a wrapper that is not valid Julia **syntax**.

`_assert_wrapper_loadable` checks that ccall signatures only name declared
types, but its scope is deliberately semantic and deliberately narrow. A
malformed *identifier* never gets that far: the file dies in the parser, and one
bad character kills the entire module.

Found on llama.cpp. DWARF spells a lambda's type as
`(lambda at ./src/llama-model-loader.cpp:1538:79)`; the parentheses, slashes and
colons reached a struct field, and all **98,094 lines** of the wrapper were a
syntax error — every one of 4,990 functions dead, discovered only when a user
tried to `include` it. Parsing the text we are about to write costs a couple of
seconds and turns that into a generation-time failure naming the exact line.

Deliberately a syntax check only: it makes no claim about whether the module
runs, just that a parser accepts it.
"""
function _assert_wrapper_parses(wrapper_content::AbstractString, module_name::AbstractString)
    function fail(detail)
        # The rejected source is the only way to find the offending line, and the
        # guard's whole point is that it never reaches the wrapper path. Dump it
        # so the emitter bug is debuggable instead of merely reported.
        dump_path = joinpath(tempdir(), "replibuild_rejected_$(module_name).jl")
        try
            write(dump_path, wrapper_content)
        catch
            dump_path = "<could not write dump>"
        end
        # Truncated: an embedded error node renders the surrounding expression,
        # which on a 98k-line module ran to 340 KB and buried the message.
        detail_str = first(string(detail), 1200)
        error("""
            Refusing to write wrapper '$module_name': the generated source is not \
            valid Julia syntax. Writing it would produce a file that fails at parse \
            time, disabling every function in the module.

            $detail_str

            Rejected source written to:
              $dump_path

            This is an emitter bug, not a configuration problem — some C++ spelling \
            reached an identifier position without being sanitized. Fix the emitter \
            (see _sanitize_cpp_type_name / _sanitize_c_type_name for types, \
            _julia_function_name for function names), not the library.
            """)
    end

    parsed = try
        Meta.parseall(wrapper_content; filename = "$(module_name).jl")
    catch e
        e isa Base.Meta.ParseError || rethrow()
        fail(sprint(showerror, e))
    end

    # Older/alternative parsers embed the failure instead of raising it.
    stack = Any[(parsed, false)]
    while !isempty(stack)
        (node, quoted) = pop!(stack)
        node isa Expr || continue
        # A `$` the generator did not mean: a C name with a `$` in it spelled
        # as a symbol (`s === :_vptr$Base`, clang's vtable pointer) parses as
        # a call of `$`, and nothing binds `$`, so the first call that reaches
        # it is `UndefVarError: $` (concurrencpp's byte-blob accessors,
        # 2026-12-12). No wrapper calls `$`, and a `$` outside a quote is
        # never meant. Inside a string it interpolates, which generated
        # messages do on purpose (`"no field \$s"`): not this check's.
        if (node.head === :call && !isempty(node.args) && node.args[1] === :$) ||
           (node.head === :$ && !quoted)
            fail("a `\$` outside a string: `$(first(string(node), 200))`. A C name with " *
                 "a `\$` reached a symbol or identifier without the field namer " *
                 "(`_blob_member_name`, `make_cpp_identifier`).")
        end
        if node.head === :error || node.head === :incomplete
            # args[1] is the ParseError / message; the node itself carries the
            # whole surrounding expression and is useless in a log line.
            fail(isempty(node.args) ? node.head : node.args[1])
        end
        # `module 3cCallF21` parses without an error, as a module named `3` whose
        # body starts with `cCallF21`, and only fails at load (abi_fuzz M1).
        if node.head === :module && length(node.args) >= 2 && !(node.args[2] isa Symbol)
            fail("the module name is not an identifier: `module $(node.args[2]) …`")
        end
        # A quote interpolates with `$`, and so may a macro's argument (`@eval`).
        inner = quoted || node.head === :quote || node.head === :macrocall
        for a in node.args
            push!(stack, (a, inner))
        end
    end
    return nothing
end

# =============================================================================
# TIER 1: BASIC WRAPPER (Symbol-Only)
# =============================================================================

"""
    wrap_basic(config::RepliBuildConfig, library_path::String; generate_docs::Bool=true)

Generate basic Julia wrapper from binary symbols only (no headers required).

Quality: ~40% - Conservative types, placeholder signatures, requires manual refinement.
Use when: Headers not available, quick prototyping, binary-only distribution.
"""
function wrap_basic(config::RepliBuildConfig, library_path::String; generate_docs::Bool=true)

    if !isfile(library_path)
        error("Library not found: $library_path")
    end

    # Create type registry
    registry = create_type_registry(config)

    # Extract symbols
    symbols = extract_symbols(library_path, registry, demangle=true, method=:nm)

    if isempty(symbols)
        @warn "No symbols found in library"
        return nothing
    end

    # [wrap] exclude_symbols applies here too. This is the degraded no-metadata
    # path, but a filter that works on one wrap path and is silently inert on
    # the other is worse than no filter: the config reads as honoured and the
    # excluded symbols come back.
    if !isempty(config.wrap.exclude_symbols)
        (matches, hit) = _glob_matcher(config.wrap.exclude_symbols)
        before = length(symbols)
        symbols = filter(s -> !(matches(s.name) || matches(_own_signature(s.demangled_name)) ||
                                matches(s.julia_name)), symbols)
        unmatched = [p for p in config.wrap.exclude_symbols if hit[p] == 0]
        if !isempty(unmatched)
            error("""
            [wrap] exclude_symbols: $(length(unmatched)) pattern(s) matched nothing:
              $(join(unmatched, "\n  "))

            Patterns are anchored globs (* and ?), not regexes — a pattern must
            match a whole symbol name, so use "foo_*" to match a prefix. Check
            what is present with:
              nm -D --defined-only $(library_path) | c++filt""")
        end
        if isempty(symbols)
            error("""
            [wrap] exclude_symbols removed all $before symbol(s) — the wrapper
            would be empty. Check for an over-broad glob such as "*".""")
        end
        println("  filter: dropped $(before - length(symbols)) symbol(s) via " *
                "$(length(config.wrap.exclude_symbols)) pattern(s)")
    end

    # Filter functions and data
    functions = filter(s -> s.symbol_type == :function, symbols)
    data_symbols = filter(s -> s.symbol_type == :data, symbols)

    # Generate wrapper module
    module_name = get_module_name(config)
    # The basic generator names functions after their symbols and asks no
    # derivation, so a rename table has nothing to apply to: say so rather
    # than bind the old names under a config that promises new ones.
    isempty(config.wrap.rename) || error("""
        [wrap.rename] needs compilation metadata: this wrap has none ($(metadata_file)
        is absent), so the basic generator binds every function under its symbol name.
        Build first, or drop the table.""")
    isempty(config.wrap.rename_types) || error("""
        [wrap.rename_types] needs compilation metadata: this wrap has none ($(metadata_file)
        is absent). Build first, or drop the table.""")
    isempty(config.wrap.blocking) || error("""
        [wrap] blocking needs compilation metadata: this wrap has none ($(metadata_file)
        is absent). Build first, or drop the key.""")
    isempty(config.wrap.lengths) || error("""
        [wrap.lengths] needs compilation metadata: this wrap has none ($(metadata_file)
        is absent). Build first, or drop the table.""")
    wrapper_content = generate_basic_module(config, library_path, functions, data_symbols,
                                           module_name, registry, generate_docs)

    # Write to file
    output_dir = get_output_path(config)
    mkpath(output_dir)
    output_file = joinpath(output_dir, "$(module_name).jl")

    _write_wrapper(output_file, wrapper_content, module_name)

    return output_file
end

"""
Generate basic wrapper module content.
"""
function generate_basic_module(config::RepliBuildConfig, lib_path::String,
                               functions::Vector{SymbolInfo}, data_symbols::Vector{SymbolInfo},
                               module_name::String, registry::TypeRegistry, generate_docs::Bool)

    # Header with metadata
    header = """
    # Auto-generated Julia wrapper for $(config.project.name)
    # Generated: $(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))
    # Generator: RepliBuild Wrapper (Basic: Symbol extraction)
    # Library: $(basename(lib_path))

    """

    content = header

    # Module declaration
    content *= "module $module_name\n\n"
    content *= "const Cintptr_t = Int\n"
    content *= "const Cuintptr_t = UInt\n\n"
    content *= "using Libdl\n\n"

    # Library management
    content *= """
    # =============================================================================
    # LIBRARY MANAGEMENT
    # =============================================================================

    const _LIB_PATH = $(repr(abspath(lib_path)))
    const _LIB = Ref{Ptr{Nothing}}(C_NULL)
    const _LOAD_ERRORS = String[]

    function __init__()
        try
            _LIB[] = Libdl.dlopen(_LIB_PATH, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
        catch e
            push!(_LOAD_ERRORS, string(e))
            @error "Failed to load library $(basename(lib_path))" exception=e
        end
    end

    \"""
        is_loaded()

    Check if the library is successfully loaded.
    \"""
    is_loaded() = _LIB[] != C_NULL

    \"""
        get_load_errors()

    Get any errors that occurred during library loading.
    \"""
    get_load_errors() = copy(_LOAD_ERRORS)

    \"""
        get_lib_path()

    Get the path to the underlying library.
    \"""
    get_lib_path() = _LIB_PATH

    # Safety check macro
    macro check_loaded()
        quote
            if !is_loaded()
                error("Library not loaded. Errors: ", join(get_load_errors(), "; "))
            end
        end
    end

    """

    # Function wrappers
    content *= """
    # =============================================================================
    # FUNCTION WRAPPERS
    # =============================================================================

    """

    function_count = 0
    exports = String["is_loaded", "get_load_errors", "get_lib_path"]

    for func in functions
        if function_count >= 50
            break  # Limit to avoid huge files
        end

        func_wrapper = generate_basic_function_wrapper(func, registry, generate_docs)
        if !isnothing(func_wrapper)
            content *= func_wrapper * "\n"
            push!(exports, func.julia_name)
            function_count += 1
        end
    end

    if length(functions) > 50
        content *= """
        # ... and $(length(functions) - 50) more functions omitted
        # Regenerate with headers for complete wrapping:
        #   RepliBuild.wrap("$lib_path", headers=["your_header.h"])

        """
    end

    # Library info function
    content *= """
    # =============================================================================
    # METADATA
    # =============================================================================

    \"""
        library_info()

    Get information about the wrapped library.
    \"""
    function library_info()
        return Dict{Symbol,Any}(
            :name => "$(config.project.name)",
            :path => _LIB_PATH,
            :loaded => is_loaded(),
            :tier => :basic,
            :type_safety => "40% (conservative placeholders)",
            :functions_wrapped => $function_count,
            :functions_total => $(length(functions)),
            :data_symbols => $(length(data_symbols))
        )
    end

    """

    push!(exports, "library_info")

    # Exports — filtered against the body emitted so far. `content` at this point
    # is the entire module apart from its closing `end`, which parseall must see
    # or the whole body reads as unparseable and no filtering happens.
    content *= "# Exports\n"
    content *= _export_statement(exports, content * "\nend\n")

    content *= "end # module $module_name\n"

    return content
end

"""
Generate wrapper for a single function (basic tier).
"""
function generate_basic_function_wrapper(func::SymbolInfo, registry::TypeRegistry, generate_docs::Bool)
    if isempty(func.julia_name)
        return nothing
    end

    # For basic tier, we use conservative Any types since we don't have parameter info
    wrapper = ""

    if generate_docs
        wrapper *= """
        \"""
            $(func.julia_name)(args...)

        Wrapper for C/C++ function `$(func.demangled_name)`.

        Signature uses placeholder types. Actual types unknown without headers.
        Return type and parameters may need manual adjustment.

        # C/C++ Symbol
        `$(func.name)`
        \"""
        """
    end

    wrapper *= """
    function $(func.julia_name)(args...)
        @check_loaded()
        ccall((:$(func.name), _LIB[]), Any, (), args...)
    end

    """

    return wrapper
end

# =============================================================================
# TIER 2: ADVANCED WRAPPER (Header-Aware via Clang.jl)
# =============================================================================

"""
    wrap_with_clang(config::RepliBuildConfig, library_path::String, headers::Vector{String}; generate_docs::Bool=true)

Generate advanced Julia wrapper using Clang.jl for type-aware binding generation.

Quality: ~85% - Accurate types from headers, production-ready with minor tweaks.
Use when: Headers available, need type safety, production deployment.
"""
function wrap_with_clang(config::RepliBuildConfig, library_path::String, headers::Vector{String};
                        generate_docs::Bool=true)

    if !isfile(library_path)
        error("Library not found: $library_path")
    end

    if isempty(headers)
        error("Headers required for advanced wrapping")
    end

    # Verify headers exist
    for header in headers
        if !isfile(header)
            @warn "Header not found: $header"
        end
    end

    # Build config for ClangJLBridge
    clang_config = Dict(
        "project" => Dict("name" => config.project.name),
        "compile" => Dict("include_dirs" => config.compile.include_dirs,
                          "late_include_dirs" => Compiler.late_include_dirs(config)),
        "binding" => Dict(
            "use_ccall_macro" => false,
            "add_doc_strings" => generate_docs,
            "use_julia_native_enum" => true
        )
    )

    output_file = ClangJLBridge.generate_bindings_clangjl(clang_config, library_path, headers)

    if isnothing(output_file)
        error("Binding generation failed")
    end

    return output_file
end

# =============================================================================
# TIER 3: INTROSPECTIVE WRAPPER (Metadata-Rich)
# =============================================================================

"""
    wrap_introspective(config::RepliBuildConfig, library_path::String, headers::Vector{String};
                       generate_docs::Bool=true, aot_compile=nothing)

Generate introspective Julia wrapper using compilation metadata for perfect type accuracy.

Quality: ~95% - Exact types from compilation, language-agnostic, zero manual configuration.
Use when: Metadata available from RepliBuild compilation, need perfect bindings.

This is the culmination of RepliBuild's vision: automatic, accurate, language-agnostic wrapping.
`aot_compile` is the AOT stage; see `wrap_library`.
"""
function wrap_introspective(config::RepliBuildConfig, library_path::String, headers::Vector{String};
                           generate_docs::Bool=true, aot_compile=nothing, graph_imports=nothing,
                           blocking::Union{Nothing,_BlockingCalls}=nothing,
                           lengths::Union{Nothing,_Lengths}=nothing)

    if !isfile(library_path)
        error("Library not found: $library_path")
    end

    # Load compilation metadata
    metadata_file = joinpath(dirname(library_path), "compilation_metadata.json")
    if !isfile(metadata_file)
        error("Compilation metadata not found: $metadata_file\nRun RepliBuild.build() first to generate metadata")
    end

    metadata = _read_json(metadata_file)

    if !haskey(metadata, "functions")
        error("Invalid metadata: missing 'functions' key")
    end

    # Backstop for `wrap()` run on its own. The real diagnosis lives in
    # Compiler.verify_wrap_surface (R1), which runs during build() and can still
    # see the binary's dynamic table; this only catches metadata that was already
    # empty on disk — a stale artifact from a build that predates that guard, or
    # one whose binary has since been replaced.
    # A graph library whose surface is its globals alone (the build's guard
    # counted them, `Compiler._exported_globals`) wraps their accessors.
    graph_data = config.graph !== nothing && !isempty(get(metadata, "globals", ()))
    if isempty(metadata["functions"]) && !graph_data
        error("""
        No functions in compilation metadata — the wrapper would be empty.

        $(metadata_file)
        reports function_count = 0.

        Re-run RepliBuild.build() and read its error: the wrap-surface guard
        there inspects the binary itself and will say WHY the surface collapsed
        (almost always `-fvisibility=hidden` against an inert export macro).""")
    end

    # [wrap] exclude_symbols — drop symbols the wrapper should not contain.
    # Before the module generators see the metadata, so an excluded
    # symbol produces neither a binding nor a thunk site.
    before_filter = isempty(config.wrap.exclude_symbols) ? Any[] : metadata["functions"]      # (`_match_blocking!`)
    if !isempty(config.wrap.exclude_symbols)
        filt = _apply_symbol_filter!(metadata, config.wrap.exclude_symbols)

        # A pattern that matches nothing is the stale-filter failure: the symbol
        # it named was renamed, or the glob was mistyped, and either way the
        # user believes something is being excluded that is not. Silence here
        # means the wrapper quietly regrows a surface someone deliberately cut.
        if !isempty(filt.unmatched)
            error("""
            [wrap] exclude_symbols: $(length(filt.unmatched)) pattern(s) matched nothing:
              $(join(filt.unmatched, "\n  "))
            $(_return_type_pattern_note(filt.return_type_only))
            Every pattern must match at least one exported function or global.
            A pattern that matches nothing is either stale — the symbol was
            renamed or dropped upstream — or mistyped, and in both cases the
            filter is not doing what its author thinks.

            These are globs (* and ?), NOT regexes, and they are anchored: a
            pattern must match a WHOLE symbol name. To match a prefix, end it
            with * (e.g. "matmul_*", not "matmul_").

            Check the names actually present:
              nm -D --defined-only $(library_path) | c++filt

            Then fix or remove the pattern.""")
        end

        if isempty(metadata["functions"])
            error("""
            [wrap] exclude_symbols removed every function — the wrapper would be empty.

            $(length(config.wrap.exclude_symbols)) pattern(s) dropped all
            $(filt.functions_dropped) function(s) from the metadata. The filter
            is meant to trim a surface, not erase it; check for an over-broad
            glob such as "*" or a bare "*_*".""")
        end

        println("  filter: dropped $(filt.functions_dropped) function(s), " *
                "$(filt.globals_dropped) global(s) via $(length(config.wrap.exclude_symbols)) pattern(s)")
    end

    # A `signed char*` return is bytes on every tier; metadata written before
    # the build mapped it so still says `Cstring` (`_signed_char_returns!`).
    _signed_char_returns!(metadata)

    # A coroutine's frame, and the copies declared in it, are the compiler's:
    # metadata built before the build left them out still has them
    # (`_drop_coroutine_frames!`).
    let frames = _drop_coroutine_frames!(metadata)
        isempty(frames) ||
            println("  wrap: $(length(frames)) coroutine frame type(s) and the records declared in them ",
                    "are the compiler's and get no struct (metadata from before the build left them out; ",
                    "rebuild): ", join(first(frames, 4), ", "), length(frames) > 4 ? ", …" : "")
    end

    # What the loader can actually resolve in this library. Shared by the two
    # filters below; `nothing` means "could not look" and both fail safe on it.
    runtime_defined = _runtime_defined_names(library_path)

    # Globals absent from the dynamic symbol table get NO accessor. Not behind
    # surface_types_only — an accessor for a symbol that is not there is a
    # guaranteed failure at the call site, never a policy choice. See
    # `_drop_unresolvable_globals!`.
    # A private or protected static member gets no accessor, and a constant
    # with no storage has none to get; say how many of each were passed over.
    let g_private = _drop_nonpublic_globals!(metadata),
        constants = get(metadata, "global_constants", nothing)
        g_private > 0 &&
            println("  wrap: $g_private private or protected static data member(s) get no accessor")
        if constants isa AbstractVector && !isempty(constants)
            println("  wrap: $(length(constants)) static member constant(s) have a value and no ",
                    "symbol, and get no accessor: ", join(first(constants, 6), ", "),
                    length(constants) > 6 ? ", …" : "")
        end
    end
    let g_dropped = _drop_unresolvable_globals!(metadata, runtime_defined)
        if g_dropped > 0
            remaining = length(get(metadata, "globals", Dict()))
            @info "wrap: $g_dropped global(s) dropped — not in the library's " *
                  "dynamic symbol table, so an accessor could not have resolved " *
                  "($remaining kept)"
        end
    end
    let unnamed = _drop_unnamed_type_globals!(metadata; runtime_defined = runtime_defined)
        isempty(unnamed) ||
            println("  wrap: $(length(unnamed)) global(s) of a lambda or another type with no name, which C++ code ",
                    "using the library cannot name (or not tell apart), get no accessor: ",
                    join(first(unnamed, 4), ", "), length(unnamed) > 4 ? ", …" : "")
    end
    # Thread-local globals: read in the calling thread through the accessor
    # the build compiled, or refused (`_thread_local_global_chunk`).
    let globals = get(metadata, "globals", nothing)
        if globals isa AbstractDict
            tls = sort!([String(k) for (k, v) in globals if _is_thread_local_global(v)])
            refused = [k for k in tls if !haskey(globals[k], "tls_accessor")]
            bound = length(tls) - length(refused)
            bound > 0 && println("  wrap: $bound thread-local global(s), read in the calling thread through an accessor")
            if !isempty(refused)
                why(k) = string(get(globals[k], "name", k), " (", get(globals[k], "tls_refused", "no accessor"), ")")
                println("  wrap: $(length(refused)) thread-local global(s) have no accessor and refuse: ",
                        join(why.(first(refused, 4)), ", "), length(refused) > 4 ? ", …" : "")
            end
        end
    end

    # [wrap] surface_types_only — emit only the types the wrap surface reaches.
    # AFTER exclude_symbols on purpose: a dropped symbol must not seed the walk,
    # so cutting the function surface also cuts the type surface it pulled in.
    # Also after the global drop above, so an unresolvable global cannot seed a
    # type either.
    if config.wrap.surface_types_only
        before = length(get(metadata, "struct_definitions", Dict()))
        named = config.wrap.language == :c ?
            String[k for r in config.types.records for k in something(Compiler._c_record_keys(metadata, r), String[])] : String[]
        tf = _apply_surface_type_filter!(metadata, config.wrap.surface_types_extra;
                                         runtime_defined=runtime_defined, named=named)

        # Same stale-filter contract as exclude_symbols: a keep-pattern naming
        # nothing means the type was renamed or the glob mistyped, and the
        # author believes something is being preserved that is not. That one is
        # worse than a stale exclude — this list exists precisely to hold on to
        # types reachability cannot see, so a silent miss DROPS API.
        if !isempty(tf.unmatched)
            error("""
            [wrap] surface_types_extra: $(length(tf.unmatched)) pattern(s) matched nothing:
              $(join(tf.unmatched, "\n  "))

            Every pattern must match at least one type in struct_definitions.
            This list is the hatch for types the reachability walk cannot see —
            callback-only structs, constant-only enums — so a pattern that
            matches nothing is not harmless: the type it was meant to keep is
            being dropped right now.

            These are globs (* and ?), NOT regexes, and they are anchored. They
            match both the raw key and its bare name, so an enum recorded as
            `__enum__Foo` is matched by `Foo`.

            Check the names actually present:
              python3 -c "import json,sys; print('\\n'.join(sorted(json.load(open(sys.argv[1]))['struct_definitions'])))" \\
                $(joinpath(dirname(library_path), "compilation_metadata.json"))

            Then fix or remove the pattern.""")
        end

        if tf.kept == 0 && before > 0
            error("""
            [wrap] surface_types_only removed every type — the wrapper would have
            no structs or enums at all.

            $(before) type(s) went in and none was reachable from any exported
            function's return type, parameters or receiver class. That is a
            reachability failure, not a trim: check that the metadata actually
            carries functions (an empty or symbol-filtered `functions` list
            reaches nothing), or set surface_types_only = false.""")
        end

        println("  surface types: kept $(tf.kept) of $(before) type(s), " *
                "dropped $(tf.dropped)" *
                (isempty(config.wrap.surface_types_extra) ? "" :
                 " (with $(length(config.wrap.surface_types_extra)) keep-pattern(s))"))
    else
        # The filter above leaves these out too, and its keep-patterns decide.
        let n = _drop_unnamed_type_records!(metadata; runtime_defined = runtime_defined)
            n > 0 && println("  wrap: $n record(s) of a lambda or another type with no name, which no exported ",
                             "function takes or returns, get no struct")
        end
    end

    functions = metadata["functions"]

    # Extract supplementary types from headers (enums, unused types, etc.)
    # Rust has no C headers — skip Clang.jl header extraction entirely
    # use_clang_jl = false skips AST-based extraction (DWARF-only path)
    include_dirs = get(metadata, "include_dirs", String[])
    late = get(metadata, "late_include_dirs", String[])
    empty_header_types = Dict("enums" => Dict(), "anon_enum_constants" => Tuple{String,String,Int128}[],
                              "constants" => Dict(), "typedefs" => Dict(), "structs" => String[])

    # [wrap] headers scopes the Clang.jl walk. Without it the `else` branch
    # below discovers every header at the top level of every `-I` the build
    # used — fine when the include dir IS the API, catastrophic when `src/`,
    # `third_party/`, ngen and the OpenCL headers share that path. onednn's
    # first wrap spent 16 minutes in libclang and emitted Level Zero and
    # gpu/intel internals on top of the DWARF it already had.
    #
    # The walk still resolves `#include`s through the full include_dirs; only
    # its STARTING SET narrows. That is the difference between scoping the pass
    # and `use_clang_jl = false`, which discards it entirely — along with the
    # macros and constant-only enums that exist nowhere else.
    #
    # An explicit `headers=` argument to wrap() still wins, so a one-off call
    # can override the manifest.
    if isempty(headers) && !isempty(config.wrap.headers)
        resolved = String[]
        unresolved = String[]
        roots = String[config.project.root]
        append!(roots, include_dirs)
        for h in config.wrap.headers
            hit = nothing
            if isabspath(h) && isfile(h)
                hit = h
            else
                for r in roots
                    cand = joinpath(r, h)
                    if isfile(cand)
                        hit = cand
                        break
                    end
                end
            end
            hit === nothing ? push!(unresolved, h) : push!(resolved, abspath(hit))
        end
        if !isempty(unresolved)
            error("""
            [wrap] headers: $(length(unresolved)) entry/entries resolved to no file:
              $(join(unresolved, "\n  "))

            Each entry is tried as an absolute path, then relative to the project
            root, then against each of the build's include dirs — i.e. the
            spelling you would put in a `#include`. A header that resolves to
            nothing means the walk silently starts from fewer files than
            intended, which is indistinguishable from a successful pass.

            Include dirs searched:
              $(isempty(include_dirs) ? "(none)" : join(include_dirs, "\n  "))

            Fix the spelling, or add the directory to [compile] include_dirs.""")
        end
        headers = resolved
        println("  header walk: scoped to $(length(headers)) header(s) from [wrap] headers")
    end

    header_types = if !config.wrap.use_clang_jl
        empty_header_types
    elseif !isempty(headers)
        try
            ClangJLBridge.extract_header_types(headers, include_dirs; late, language = config.wrap.language == :c ? :c : :cpp)
        catch e
            @warn "Clang.jl header extraction failed, falling back to DWARF-only wrapping" exception=e
            empty_header_types
        end
    else
        # Auto-discover headers from include directories
        discovered_headers = String[]
        for inc_dir in include_dirs
            if isdir(inc_dir)
                append!(discovered_headers, ClangJLBridge.discover_headers(inc_dir, recursive=false))
            end
        end
        if !isempty(discovered_headers)
            try
                ClangJLBridge.extract_header_types(discovered_headers, include_dirs; late,
                                                   language = config.wrap.language == :c ? :c : :cpp)
            catch e
                @warn "Clang.jl header extraction failed, falling back to DWARF-only wrapping" exception=e
                empty_header_types
            end
        else
            empty_header_types
        end
    end

    # Merge header types into metadata
    if !isempty(header_types["enums"])
        if !haskey(metadata, "header_enums")
            metadata["header_enums"] = header_types["enums"]
        else
            merge!(metadata["header_enums"], header_types["enums"])
        end
    end
    # The header walk names an enum by its bare name (`alpha::Mode` is `Mode`).
    # One the DWARF has under its scoped name (`Compiler._scope_shared_names!`:
    # `bare_name`) is not missing from the DWARF, and is dropped here, as it was
    # when the DWARF kept the bare name: emitted, it was a third `Mode`.
    let henums = get(metadata, "header_enums", nothing)
        if henums isa AbstractDict && !isempty(henums)
            for (k, v) in get(metadata, "struct_definitions", Dict())
                (startswith(String(k), "__enum__") && v isa AbstractDict) || continue
                b = get(v, "bare_name", nothing)
                b isa AbstractString && delete!(henums, b)
            end
        end
    end
    # The constants of anonymous enums, in declaration order: both generators
    # bind them after their enum section (`_anon_enum_constants_chunk`).
    anon = get(header_types, "anon_enum_constants", nothing)
    if anon !== nothing && !isempty(anon)
        have = get!(() -> Tuple{String,String,Int128}[], metadata, "header_anon_enum_constants")
        seen = Set{String}(first.(have))
        for c in anon
            first(c) in seen || (push!(have, c); push!(seen, first(c)))
        end
    end

    # The system records a caller has to allocate (`struct sockaddr_in *out`) are
    # records of this wrapper too (`_adopt_pointee_records!`).
    let language = config.wrap.language == :c ? :c : :cpp,
        adopted = _adopt_pointee_records!(metadata, _type_sanitizer(language), language)
        isempty(adopted) ||
            println("  wrap: $(length(adopted)) system struct(s) laid out, for functions that take a pointer to one: ",
                    join(first(adopted, 6), ", "), length(adopted) > 6 ? ", …" : "")
    end

    # Cross-library type identity (TypeImports.jl), in graph mode only:
    # `graph_imports.earlier` lists the libraries wrapped before this one
    # (`_earlier_library`, topological order) and `graph_imports.subclassed`
    # the classes any library of the graph derives from. A type an earlier
    # wrapper emitted as its own is imported, not emitted again; a function an
    # earlier wrapper binds is not wrapped again. After the filters above, so a
    # surface-filtered library imports only what it reaches, and after the
    # header enums above: an enum this library's DWARF lacks but a header it
    # includes declares is a candidate too, else the header walk would emit a
    # second type for one an owner already defined (xlib's `Mode`, 2026-11-11).
    type_imports = Dict{String,Any}()
    imported_names = String[]
    if graph_imports !== nothing
        (type_imports, reports) = _resolve_type_imports(metadata, graph_imports.earlier)
        for r in reports
            println("  types: ", r)
        end
        _apply_type_imports!(metadata, type_imports)
        dropped = _drop_functions_bound_earlier!(metadata, graph_imports.earlier)
        dropped > 0 && println("  types: $dropped function(s) an earlier library of the graph binds, not wrapped again")
        # With the classes a type `surface_types_only` dropped derives from.
        metadata["graph_subclassed"] = String[String(x) for x in union(graph_imports.subclassed,
                                                                      get(metadata, "graph_subclassed", String[]))]
        metadata["earlier_placeholders"] = _earlier_placeholders(metadata, graph_imports.earlier)
        if !isempty(type_imports)
            owners = sort!(unique!(String[String(v["module"]) for v in values(type_imports)]))
            println("  types: $(length(type_imports)) imported from $(join(owners, ", "))")
        end
        imported_names = _imported_type_names(metadata["struct_definitions"],
                                              _type_sanitizer(config.wrap.language == :c ? :c : :cpp))
    end

    # The functions that wait (`[wrap] blocking`), of those left to bind.
    blocking_calls = blocking === nothing ? _BlockingCalls(config.wrap.blocking) : blocking
    _match_blocking!(blocking_calls, metadata, before_filter; cpp = config.wrap.language != :c)
    # The functions whose returned pointer has its length in a parameter (`[wrap.lengths]`).
    returned_lengths = lengths === nothing ? _Lengths(config.wrap.lengths) : lengths
    _match_lengths!(returned_lengths, metadata, before_filter)
    lengths === nothing && _check_lengths(returned_lengths; bound = false)

    # Store function pointer typedefs for callback documentation
    if haskey(header_types, "function_pointers") && !isempty(header_types["function_pointers"])
        metadata["function_pointer_typedefs"] = header_types["function_pointers"]
    end

    # Create type registry with metadata + typedef resolution table
    typedef_table = get(metadata, "typedef_table", Dict{String,Any}())
    # Convert to String,String for custom_types merge
    typedef_custom = Dict{String,String}(String(k) => String(v) for (k, v) in typedef_table if v != "Any")
    registry = create_type_registry(config, custom_types=typedef_custom)

    # AOT thunks: the last stage of this wrap.
    #
    # Which thunks a wrapper binds is decided by the generator below, so the
    # thunks library is compiled after it: the C++ generator calls `aot_stage`
    # with its thunk set, then checks the library before shipping the call
    # sites. It used to be compiled at the end of `build`, before that set
    # existed. The first build of a package guessed it (every function in the
    # metadata), one thunk the guess could not compile or link sank the whole
    # library, and wrap then refused or fell back to JIT. It saved the real set
    # to `thunk_manifest.json`, and only a second build and wrap converged.
    thunks_lib_path = ""
    aot_stage = nothing
    if config.compile.aot_thunks
        output_dir = get_output_path(config)
        lib_name = basename(library_path)
        thunks_name = replace(lib_name, ".so" => "_thunks.so", ".dylib" => "_thunks.dylib", ".dll" => "_thunks.dll")
        thunks_so = joinpath(output_dir, thunks_name)
        if registry.language != :c && config.binary.type != :executable
            thunks_lib_path = abspath(thunks_so)
            compile = aot_compile === nothing ? _thunk_builder().build_aot_thunks : aot_compile
            stage_config = config
            aot_stage = needed -> compile(stage_config, library_path;
                                          needed_symbols = Set{String}(needed))
        elseif isfile(thunks_so)
            thunks_lib_path = abspath(thunks_so)
        else
            # Only the C++ generator has an AOT stage; nothing compiles a C
            # wrapper's thunks library. JIT dispatch is built from this build's
            # metadata.
            @warn "AOT thunks enabled but $thunks_so is absent; emitting JIT dispatch"
            config = with_aot_thunks(config, false)
        end
    end

    # Generate wrapper module
    module_name = get_module_name(config)

    # The layout facts the generator records for `_type_manifest`: what each
    # emitted type measures as when it is a field, and which types carry a
    # register-class risk.
    emitted_facts = Dict{String,Any}()

    # The name screen (NameScreen.jl) judges a generation by the text it
    # produced, so the generator may run more than once. The first run is the
    # probe: every library name Julia already knows moves aside, and what the
    # text still uses of those names is the wrapper's own. A library with no
    # such name, or with only names the wrapper's text does use, is generated
    # once; otherwise a second run puts the unused ones back. The generator
    # does not modify its metadata, the AOT stage runs once per thunk set, and
    # what a run logs is held until its text stands. A failed AOT stage is the
    # wrap's, not one generation's: what it logged is kept in `aot_failure`
    # and said once, after the generations (`_report_aot_failure`), since the
    # generation that ran it need not be the one that stands.
    aot_failure = Ref{Any}(nothing)
    aot_stage === nothing || (aot_stage = _recorded_aot_stage(aot_stage, aot_failure, thunks_lib_path))
    type_sanitize = _type_sanitizer(registry.language == :c ? :c : :cpp)
    # Types and enumerators that differ only in underscores, decided once from
    # the library's own metadata: the screen, every generation and the type
    # manifest name them alike.
    # ...with the recipe's own names for types (`[wrap.rename_types]`).
    type_names = _type_name_plan(metadata, registry.language == :c ? :c : :cpp; renames = config.wrap.rename_types)
    ((wrapper_content, (needed_thunks, rename_table)), screen, wrap_metadata) =
        _screened_generations(metadata, type_sanitize; what = module_name, type_names) do generation_metadata
            # A record the screen moves carries its new name in this metadata,
            # which this generation reads; `metadata` stays the library's own.
            empty!(emitted_facts)
            # `[wrap.rename]` is active for exactly the generator run (`with_renames`),
            # and checked against the text it produced: every key renamed something,
            # and no chosen name collides with another binding.
            ((text, needed), renames) = with_blocking_calls(blocking_calls, config.wrap.rename) do
                if registry.language == :c
                    # C path: Julia's internal LLVM handles the C ABI.
                    # All dispatch goes through is_c_lto_safe() heuristics alone.
                    (generate_introspective_module_c(config, library_path, generation_metadata,
                                                     module_name, registry, generate_docs, thunks_lib_path;
                                                     emitted_facts = emitted_facts), nothing)
                else
                    # C++ path: Tier 2 is decided by is_ccall_safe alone.
                    try
                        generate_introspective_module_cpp(config, library_path, generation_metadata,
                                                          module_name, registry, generate_docs, thunks_lib_path;
                                                          aot_stage = aot_stage, emitted_facts = emitted_facts)
                    catch e
                        e isa AOTStageFailed || rethrow()
                        # Why is in `aot_failure`, said after the generations. JIT
                        # dispatch needs no companion library, and the generator
                        # does not modify `metadata`, so it can run again.
                        config = with_aot_thunks(config, false)
                        thunks_lib_path = ""            # a later generation is a JIT one too
                        aot_stage = nothing
                        empty!(emitted_facts)
                        generate_introspective_module_cpp(config, library_path, generation_metadata,
                                                          module_name, registry, generate_docs, "";
                                                          emitted_facts = emitted_facts)
                    end
                end
            end
            (text, (needed, renames))
        end
    # A failed AOT stage, said once whichever generation ran it, and written
    # into the JIT wrapper it left.
    aot_failure[] === nothing ||
        (wrapper_content = _report_aot_failure(aot_failure[], wrapper_content))
    _check_renames(rename_table, wrapper_content, module_name)
    _bind_lengths!(returned_lengths, wrapper_content)
    lengths === nothing && _check_lengths(returned_lengths)
    _check_type_renames(wrapper_content, module_name, type_names.renames)
    if !isempty(blocking_calls.patterns)
        already = Set(keys(blocking_calls.called))
        _blocking_enders!(blocking_calls, metadata, get(emitted_facts, "deleters", ()))
        wrapper_content = _with_blocking_calls(wrapper_content, blocking_calls)
        blocking === nothing && _check_blocking_calls(blocking_calls)
        _report_blocking_calls(String[n for (s, n) in blocking_calls.called if !(s in already)])
    end
    _report_uncalled_instances(config, wrapper_content, metadata;
                               earlier = graph_imports === nothing ? Any[] : graph_imports.earlier)
    _report_names_holding_directory(config, wrapper_content, metadata)
    _assert_module_name_free(wrapper_content, module_name, config.config_file; graph = config.graph !== nothing)
    let report = _screen_report(screen)
        isempty(report) ||
            println("  names: $(length(report)) library name(s) bound under another name:\n    ",
                    join(report, "\n    "))
    end
    graph_imports === nothing ||
        (imported_names = with_type_names(() -> _imported_type_names(wrap_metadata["struct_definitions"], type_sanitize),
                                          type_names))

    # Write to file
    output_dir = get_output_path(config)
    mkpath(output_dir)
    output_file = joinpath(output_dir, "$(module_name).jl")

    _write_wrapper(output_file, wrapper_content, module_name; imported = imported_names)

    # What this wrap emitted as its own, for the libraries wrapped after it in a
    # graph (`type_manifest.json`, every wrap), and the owners' definitions the
    # thunk side needs for what it imported (`type_imports.json`, removed when
    # nothing was imported). Both derived from the final text and metadata.
    _write_type_manifest(output_dir,
                         _library_named_manifest!(
                             with_type_names(type_names) do
                                 _type_manifest(wrap_metadata, wrapper_content, emitted_facts;
                                                module_name = module_name, language = registry.language,
                                                library = library_path)
                             end,
                             metadata, screen.moves))
    _write_type_imports(output_dir, type_imports)

    # Thunk manifest for dead-thunk elimination — read by JITManager to skip
    # generating MLIR thunks for functions dispatched via ccall.
    #
    # Written by `_write_thunk_manifest` inside the C++ generator, NOT here,
    # ahead of its AOT stage and on every wrap, so a refused wrap still leaves
    # the set it derived on disk. Nothing to do on the C path: it derives no
    # thunk set (`needed_thunks === nothing`) and never had a manifest.

    aot_failure[] === nothing ||
        println("  aot: ", _aot_failure_line(aot_failure[], basename(output_file)))
    println("  wrap: $(basename(output_file))")

    return output_file
end

"""
    _instance_called(text, symbol) -> Bool

Does the wrapper's text call the function `symbol`: a `ccall` target, a
thunk by its name (JIT, AOT slot or in-place), or a virtual call's thunk?
"""
_instance_called(text::AbstractString, symbol::AbstractString) =
    occursin("(:$(symbol),", text) || occursin("_mlir_ciface_$(symbol)_thunk", text) ||
    occursin("(:thunk_$(symbol),", text)

"""
    _uncalled_instances(entries, text, functions; earlier = []) -> Vector{Tuple{String,String}}

The `[types] instantiate` entries (entry => the symbols its row defines,
`Compiler._instantiated_entries`) whose functions the final wrapper text
calls under none of their symbols, each with the reason. An entry is the
recipe's own line: its function is in the wrapper under the name every C++
function gets, or this says why not. In a graph, a function one of the
`earlier` libraries' wrappers binds is called through that library's module
(`_drop_functions_bound_earlier!`), which the reason names.
"""
function _uncalled_instances(entries::AbstractDict, text::AbstractString,
                             functions::AbstractVector;
                             earlier::AbstractVector = Any[])::Vector{Tuple{String,String}}
    binder(syms) = findfirst(e -> any(in(get(e.manifest, "bound_symbols", String[])), syms), earlier)
    described = Set{String}(String(get(f, "mangled", "")) for f in functions if f isa AbstractDict)
    out = Tuple{String,String}[]
    for e in sort!(collect(keys(entries)))
        syms = String[String(s) for s in entries[e]]
        isempty(syms) && continue
        any(s -> _instance_called(text, s), syms) && continue
        owner = binder(syms)
        why = if owner !== nothing
            "$(earlier[owner].mod), a library wrapped before this one, has the function too: call it there"
        elseif !any(in(described), syms)
            "the build's metadata has no function for it (the build says why; a build older than this " *
            "RepliBuild left the standard library's out: build again)"
        elseif any(s -> occursin("Mangled symbol: `$(s)`", text), syms)
            "its wrapper function is a refusal, whose message says why"
        else
            "no function of the wrapper calls it: another C++ function took its Julia signature"
        end
        push!(out, (e, why))
    end
    return out
end

"Say, by entry, which `[types] instantiate` functions the wrapper does not call (`_uncalled_instances`)."
function _report_uncalled_instances(config::RepliBuildConfig, text::AbstractString, metadata::AbstractDict;
                                    earlier::AbstractVector = Any[])
    (isempty(config.types.instantiate) || config.wrap.language != :cpp) && return Tuple{String,String}[]
    entries = Compiler._instantiated_entries(config)
    isempty(entries) && return Tuple{String,String}[]
    uncalled = _uncalled_instances(entries, text, get(metadata, "functions", Any[]); earlier)
    # One line per reason, naming every entry it holds.
    for why in sort!(unique!(last.(uncalled)))
        named = String[e for (e, w) in uncalled if w == why]
        println("  wrap: $(Compiler._types_table(config)) instantiate: $(length(named)) entr$(length(named) == 1 ? "y is" : "ies are") ",
                "not called by the wrapper, $why: ", join(("`$e`" for e in named), ", "))
    end
    return uncalled
end

# ── Names that hold the build's directory ────────────────────────────────────

"""
    _names_holding_directory(text, dirs) -> Vector{String}

The top-level names of a wrapper's text that hold one of the directories
`dirs`, sorted. A directory is looked for as each name derivation spells it
(a type's, a function's, a global's), whole and between underscores. One of a
single component (`/src`) is not looked for: `src` alone in a name says nothing.
"""
function _names_holding_directory(text::AbstractString, dirs)::Vector{String}
    whole = sort!(unique!(String[rstrip(String(d), ['/', '\\']) for d in dirs if isabspath(String(d))]); by = length)
    filter!(d -> count(!isempty, split(d, r"[/\\]")) > 1, whole)
    tops = String[]                       # a directory below another is found by that one
    foreach(d -> any(t -> startswith(d, t * "/"), tops) || push!(tops, d), whole)
    forms = String[]
    for d in tops
        # A function's name spells `/` as a word, so what follows is no boundary.
        push!(forms, "(?<![A-Za-z0-9])$(strip(_curated_cpp_type_name(d), '_'))(?![A-Za-z0-9])",
              "(?<![A-Za-z0-9])$(strip(make_cpp_identifier(d), '_'))(?![A-Za-z0-9])",
              "(?<![A-Za-z0-9])$(strip(_curated_function_name(d, ""), '_'))")
    end
    pattern = Regex(join(unique!(forms), "|"))
    (isempty(forms) || !occursin(pattern, text)) && return String[]
    return sort!([n for n in _defined_names(text) if occursin(pattern, n)])
end

"""
Warn about every name of the wrapper that holds the directory it was built in
(`_names_holding_directory`): the project's, its dependencies', an include
directory's. Such a name is another one in every checkout, so no caller can
rely on it. A warning and no refusal: the function behind it is right, and one
name is not worth the module.
"""
function _report_names_holding_directory(config::RepliBuildConfig, text::AbstractString, metadata::AbstractDict)
    dirs = String[abspath(config.project.root), abspath(get_cache_path(config))]
    for dep in values(config.dependencies.items)
        isempty(dep.path) || push!(dirs, abspath(joinpath(config.project.root, dep.path)))
    end
    append!(dirs, String.(something(get(metadata, "include_dirs", nothing), String[])))
    names = _names_holding_directory(text, dirs)
    isempty(names) ||
        @warn "wrap: $(length(names)) name(s) of the wrapper hold the directory it was built in, and are other " *
              "names in another checkout. This is a defect of RepliBuild, please report it: " *
              join(first(names, 4), ", ") * (length(names) > 4 ? ", …" : "")
    return names
end

# ── A failed AOT stage ───────────────────────────────────────────────────────
#
# The stage runs inside a generation, whose logs the name screen holds and
# releases only if that generation's text stands (`_screened_generations`).
# The stage runs once per thunk set, so when the screen generates the wrapper
# again it is not run again, and a failure in the first generation used to be
# dropped with that generation's logs: `wrap` wrote a JIT wrapper and said
# nothing (yamlcpp, whose `YAML::Exception` makes every wrap generate twice).

"""
    _recorded_aot_stage(stage, failure, thunks_lib) -> Function

`stage` (`needed -> Bool`), run once per thunk set. What it logs while it
succeeds goes where it always went, to the generation that ran it. When it
writes no library, what it logged is held in `failure[]` with the reason it
gives (`_aot_failure_reason`), for `_report_aot_failure` to say after the
generations. A stage that throws says what it said and the error propagates.
"""
function _recorded_aot_stage(stage, failure::Ref{Any}, thunks_lib::AbstractString)
    staged = Dict{Vector{String},Bool}()
    return function (needed)
        key = sort!(String[String(n) for n in needed])
        haskey(staged, key) && return staged[key]
        (ok, held) = _holding_logs(() -> stage(needed))
        ok = ok === true
        if ok
            _release_logs(held)
        else
            failure[] = (thunks_lib = String(thunks_lib), records = held.records,
                         reason = _aot_failure_reason(held.records))
        end
        staged[key] = ok
        return ok
    end
end

"""
    _aot_failure_reason(records) -> String

One line saying why the AOT stage wrote no library, from what it logged: the
first line of the message of the first warning or error, or of the exception it
carries (`ThunkBuilder` logs `exception = e`), followed by the first `error:`
line of that text when there is one after it (MLIR's verifier and parser, a
linker), which is the line that names the thunk. `loc(…)` prefixes are cut.
"""
function _aot_failure_reason(records)::String
    for (args, kwargs) in records
        level = args[1]
        level >= CoreLogging.Warn || continue
        kw = Dict{Symbol,Any}(kwargs)
        ex = get(kw, :exception, nothing)
        ex isa Tuple && (ex = first(ex))
        text = ex === nothing ? string(args[2]) : sprint(showerror, ex)
        lines = String[strip(l) for l in split(text, '\n') if !isempty(strip(l))]
        isempty(lines) && continue
        first_line = lines[1]
        err = findfirst(l -> occursin(r"\berror:"i, l), lines)
        reason = first_line
        if err !== nothing && err > 1
            e = replace(lines[err], r"loc\((?:\"[^\"]*\"|[^()])*\):\s*" => "")
            reason = rstrip(first_line, ['.', ':']) * ": " * e
        end
        length(reason) > 400 && (reason = first(reason, 400) * " …")
        return reason
    end
    return "the stage wrote no thunks library and logged no reason"
end

"""
    _report_aot_failure(failure, text) -> String

Say once that the AOT stage failed: what the stage logged, then that the
wrapper dispatches through the JIT and why. Returns `text`, the JIT wrapper,
with that said in its header too.
"""
function _report_aot_failure(failure, text::AbstractString)::String
    _release_logs(_HeldLogs(CoreLogging.current_logger(), failure.records))
    @warn "AOT thunks were not compiled, so $(basename(failure.thunks_lib)) is absent; emitting JIT " *
          "dispatch. The AOT stage failed: $(failure.reason)"
    note = "# Dispatch: JIT. [compile] aot_thunks asked for $(basename(failure.thunks_lib)), and the AOT " *
           "stage failed: " * replace(failure.reason, r"[\r\n]+" => " ") * "\n"
    anchor = "\n# Metadata: compilation_metadata.json\n"
    i = findfirst(anchor, text)
    i === nothing && return note * text
    return text[1:last(i)] * note * text[nextind(text, last(i)):end]
end

_aot_failure_line(failure, wrapper::AbstractString) =
    "no $(basename(failure.thunks_lib)), the AOT stage failed ($(failure.reason)); $wrapper " *
    "dispatches through the JIT"


"""
    generate_vararg_wrappers(func_name, mangled, julia_name, params, return_type, overloads, generate_docs, demangled) -> (code, export_names)

Generate typed overload wrappers for a variadic C function.
Julia's `ccall` requires fixed signatures, so we generate:
- A base wrapper with only the fixed (non-variadic) parameters
- Typed overloads for each signature listed in `overloads`
All varargs wrappers use the `@ccall` semicolon form (never JIT/thunks): the
`;` marks where varargs begin, so the call lowers to a true variadic
foreigncall. On x86-64 SysV that makes codegen set AL to the number of vector
registers used before the call — the callee's `va_start` prologue gates its
XMM spill on AL, so a non-variadic call site (flat type tuple) only reads
float varargs correctly when leftover AL happens to be nonzero.
"""
# Types a [wrap.varargs] overload entry may name. These strings are written
# verbatim into generated signatures and @ccall annotations, so an unchecked
# typo ("Cnit") surfaces as an UndefVarError when the WRAPPER loads — naming
# neither the TOML entry nor the function. Validate here, at wrap time, with
# an error that names both.
const _VARARG_ALLOWED_TYPES = Set([
    "Cstring", "Cwstring",
    "Cint", "Cuint",
    "Clong", "Culong", "Clonglong", "Culonglong",
    "Cintmax_t", "Cuintmax_t", "Csize_t", "Cssize_t", "Cptrdiff_t", "Cwchar_t",
    "Cdouble", "Cintptr_t", "Cuintptr_t",
    "Int32", "Int64", "Int128", "Int",
    "UInt32", "UInt64", "UInt128", "UInt",
    "Float64",
])

# C DEFAULT ARGUMENT PROMOTION (C11 6.5.2.2p6-7). In the variadic part of a call
# `float` becomes `double` and every integer type of rank below `int` becomes
# `int`, so these types NEVER occupy a variadic slot — there is no ABI in which
# a caller writes 4 bytes into a slot the callee reads with `va_arg(ap, double)`.
#
# `@ccall f(fixed…; va_1::Cfloat)` writes exactly Cfloat: Julia does not promote,
# and nothing else in this generator does either. The callee then reads 8 bytes
# where 4 were written and formats whatever followed — WRONG OUTPUT, NO CRASH,
# which is the worst failure mode a printf wrapper has. It cannot be caught
# downstream: the wrapper loads, the ccall is well-formed, and only the rendered
# text is wrong. So it is rejected here, at wrap time, naming the type to use.
const _VARARG_PROMOTED_TO = Dict(
    "Cfloat" => "Cdouble", "Float32" => "Cdouble", "Float16" => "Cdouble",
    "Cchar"  => "Cint", "Cuchar"  => "Cint",
    "Cshort" => "Cint", "Cushort" => "Cint",
    "Bool"   => "Cint",
    "Int8"   => "Cint", "UInt8"   => "Cint",
    "Int16"  => "Cint", "UInt16"  => "Cint",
)

function _validate_vararg_type(func_name::String, t::String)
    # `Any` in a `@ccall` slot is not "whatever the caller passes": it passes
    # the Julia object itself, its `jl_value_t*`. So the C function reads the
    # address of the box, never the value: Hub lua's
    # `lua_pushfstring_Any(L, "%p", Ptr{Cvoid}(0x1234))` printed a heap address
    # with no error (audit, 2026-12-05). No value Julia holds crosses a variadic
    # slot correctly that way, so it is refused, not deprecated.
    if t == "Any"
        error("""
            RepliBuild: 'Any' cannot name a variadic argument in [wrap.varargs.$func_name].
            A @ccall slot typed Any passes the Julia object's own address (a
            jl_value_t*), not its value, so the call succeeds and the C function
            reads the wrong thing. For a C pointer (`%p`, `void *`) use "Ptr{Cvoid}":
                $func_name = [["Ptr{Cvoid}"]]
            The overload still takes a Ptr, a Ref or an array, and passes the
            address it holds.
            """)
    end
    if haskey(_VARARG_PROMOTED_TO, t)
        promoted = _VARARG_PROMOTED_TO[t]
        error("""
            RepliBuild: '$t' cannot name a variadic argument in [wrap.varargs.$func_name].
            C default argument promotion converts it to `$promoted` before the callee
            ever sees it, so a slot declared '$t' is the wrong WIDTH — the call
            succeeds and the callee reads garbage. Use "$promoted" instead:
                $func_name = [["$promoted"]]
            (If the C prototype says `$t`, that is the pre-promotion declaration;
            the variadic slot still holds a $promoted.)
            """)
    end
    t in _VARARG_ALLOWED_TYPES && return
    m = match(r"^Ptr\{([A-Za-z_][A-Za-z0-9_]*)\}$", t)
    m !== nothing && return   # Ptr{AnyIdentifier} — struct pointers included
    error("""
        RepliBuild: invalid type '$t' in [wrap.varargs.$func_name].
        Each overload entry lists the VARIADIC argument types as strings, e.g.
            $func_name = [["Cstring"], ["Cint", "Cdouble"]]
        Allowed: $(join(sort!(collect(_VARARG_ALLOWED_TYPES)), ", ")), or Ptr{...}.
        """)
end

# The type a variadic slot ACCEPTS in the generated signature. The @ccall keeps
# the declared type, where cconvert/unsafe_convert run and their results stay
# rooted for the call — so widening here changes nothing about the ABI and is
# what lets `f_Cint(fmt, 42)` work at all (`42` is Int64; Cint is Int32, and a
# `::Cint` signature rejects it before the ccall is ever reached).
#
# Safe against ambiguity by construction: every overload is its own named
# function (`f_Cint`, `f_Cdouble`), so no two of these signatures compete.
function _vararg_sig_type(t::String)
    (t == "Cstring" || t == "Cwstring") && return "Union{AbstractString,$t}"
    startswith(t, "Ptr{") && return "Any"
    t in ("Cdouble", "Float64") && return "Real"
    return "Integer"   # every remaining allowed type is an integer type
end

# Overload names are derived from the type list; Ptr{Cvoid} would otherwise
# produce `f_Ptr{Cvoid}` — a syntax error in the generated wrapper.
_vararg_name_part(t::String) = replace(t, r"[{}]" => "")

function generate_vararg_wrappers(func_name::String, mangled::String, julia_name::String,
                                  params::Vector, return_type,
                                  overloads::Vector{Vector{String}},
                                  generate_docs::Bool, demangled::String, lang::Symbol;
                                  cstring_free::String="",
                                  conflicts::Vector{String}=String[],
                                  trap::Union{Nothing,Function}=nothing,
                                  sret=nothing)
    code = ""
    export_names = String[]

    for va_types in overloads, t in va_types
        _validate_vararg_type(func_name, t)
    end
    if length(unique(overloads)) != length(overloads)
        error("RepliBuild: duplicate overload signature in [wrap.varargs.$func_name] — " *
              "each entry must list a distinct variadic type tuple.")
    end

    # This path `continue`s past the generators' own refusals, so they trap
    # here, under every name it would have defined:
    #   * a fixed parameter or the return crosses by value a record whose name
    #     several types share (`conflicts`, from `FunctionGen.conflict_crossings`):
    #     every @ccall below would declare whichever definition the metadata kept;
    #   * `trap`, the generator's own verdict on the fixed parameters and the
    #     return, as a function of the Julia name that returns the stub's body:
    #     GeneratorC's `_c_byvalue_verdict` (`long double`, a SysV
    #     register-window blob, an over-aligned stack slot), and GeneratorCpp's
    #     `long double`, unmapped types and `vararg_crossing_refusals` (every
    #     value its plain path sends to a thunk, which makes no variadic call).
    #     The plain path used to be the only one that asked (W5, 2026-10-24;
    #     GeneratorCpp's records, 2026-11-29).
    trap_body = !isempty(conflicts) ? (n -> _conflict_trap_body(n, conflicts)) : trap
    if trap_body !== nothing
        names = vcat(julia_name, ["$(julia_name)_$(join(map(_vararg_name_part, va_types), "_"))"
                                  for va_types in overloads])
        why = !isempty(conflicts) ?
            "passes a type by value whose name several types\n            in this library share, so no call can be emitted for it. The error says which." :
            "crosses a type by value that no `ccall` can carry\n            correctly, so no call is emitted for it. The error says which."
        stubs = join(("""
            \"\"\"
                $n(args...)

            **Unavailable.** `$demangled` $why

            - Mangled symbol: `$mangled`
            \"\"\"
            function $n(args...)
            $(trap_body(n))end

            """ for n in names), "")
        return (stubs, names)
    end

    # Build fixed parameter info
    fixed_param_names = String[]
    fixed_param_types = String[]  # Julia/ccall types
    fixed_julia_sig_types = String[]  # Ergonomic types for signature
    # The expression the @ccall argument is bound to, `nothing` for the name itself
    fixed_convert = Union{Nothing,String}[]

    for param in params
        # Skip the varargs placeholder — compare the raw name: sanitization
        # mangles it to "varargs_", so checking the safe name never matched
        # and the placeholder leaked into signatures as `varargs_::`
        if param["name"] == "varargs..."
            continue
        end
        safe_name = _argument_name(lang == :c ? make_c_identifier(param["name"]) : make_cpp_identifier(param["name"]),
                                   length(fixed_param_names) + 1; taken = fixed_param_names)
        push!(fixed_param_names, safe_name)

        julia_type = param["julia_type"]
        carrier = get(param, "byval_carrier", nothing)
        if carrier !== nothing
            # A record C passes in a 16-byte-aligned stack slot crosses inside
            # the carrier type the generator chose (`GeneratorC._c_byval_param_shape`);
            # the signature keeps the record's own type.
            push!(fixed_param_types, String(carrier))
            push!(fixed_julia_sig_types, julia_type)
            push!(fixed_convert, "_rb_byval16($safe_name, $carrier)")
            continue
        end
        push!(fixed_param_types, julia_type)

        # Ergonomic type mapping (same logic as main wrapper gen)
        if julia_type in (lang === :c ? _C_INTEGER_PARAM_CTYPES : ("Cint", "Clong", "Cshort"))
            # C's fixed integer parameters take an enum too (`_C_INTEGER_PARAM`,
            # raylib's `TraceLog(LOG_INFO, …)`); a C++ one stays `Integer`,
            # where an enum overload may stand beside it.
            push!(fixed_julia_sig_types, lang === :c ? _C_INTEGER_PARAM : "Integer")
            push!(fixed_convert, _integer_arg_conversion(julia_type, safe_name))
        elseif lang === :c && get(param, "open_enum", false) == true
            # An open enum takes an integer too, converted by the enum's
            # constructor, as in GeneratorC's plain path.
            push!(fixed_julia_sig_types, "Union{$julia_type, Integer}")
            push!(fixed_convert, "$julia_type($safe_name)")
        elseif lang === :c && get(param, "bitflag_base", nothing) !== nothing
            # A bitmask enum (an integer alias) is an integer parameter,
            # converted to the integer it is an alias of, as in GeneratorC's
            # plain path (`_bitflag_enum_type_bases`).
            push!(fixed_julia_sig_types, _C_INTEGER_PARAM)
            push!(fixed_convert, _integer_arg_conversion(String(param["bitflag_base"]), safe_name))
        elseif startswith(julia_type, "Ptr{")
            push!(fixed_julia_sig_types, "Any")
            # A pointer to plain `char` (a format string): `Cstring` semantics
            # for a string, as on the plain path (`_cstring_param_arg`).
            push!(fixed_convert, _cstring_param_arg(safe_name, String(get(param, "c_type", "")), julia_type))
        elseif haskey(param, "real_type")
            # A C++ `double` or `float` that takes other real numbers (`_real_levels`),
            # or a fixed-width integer that takes any (`_fixed_integer_positions`).
            push!(fixed_julia_sig_types, String(param["real_type"]))
            push!(fixed_convert, _integer_arg_conversion(julia_type, safe_name))
        else
            push!(fixed_julia_sig_types, julia_type)
            push!(fixed_convert, nothing)
        end
    end

    julia_return_type = get(return_type, "julia_type", "Cvoid")
    c_return_type = String(get(return_type, "c_type", ""))

    # An `Any` return whose C type is an aggregate is a by-value struct return
    # the mapper could not NAME, and no ABI-correct call can be emitted for it.
    #
    # `Any` in a foreign return position tells Julia the callee returned a
    # `jl_value_t*`, so the result is dereferenced as a Julia object — a segfault
    # inside dispatch, far from the call site. Degrading to `Cvoid` is not the
    # escape either: a MEMORY-class aggregate comes back through a hidden sret
    # pointer, so dropping the value leaves the ABI wrong rather than merely
    # lossy.
    #
    # Live case: llama.cpp's `format[abi:cxx11]` returns `std::basic_string`,
    # correctly absent from `struct_definitions` because cf09702 drops STL types,
    # so nothing can name it. The `::Any` ccall shipped for as long as the
    # function has existed; `_assert_no_any_ccall_return` is what finally refused
    # it, and refusing the whole wrapper takes 5,614 working functions with it.
    #
    # So refuse at the CALL SITE instead, exactly as the C++ generator already
    # does for unmappable parameters: the module loads, everything else works,
    # and this one function explains itself to anyone who calls it.
    if julia_return_type == "Any" && !isempty(c_return_type) &&
       c_return_type != "unknown" &&
       _aggregate_return_spelling(c_return_type)
        trap = """
        \"\"\"
            $julia_name(args...)

        **Unavailable.** `$func_name` returns `$c_return_type` by value, a type
        RepliBuild could not map, so no ABI-correct call can be emitted. Calling
        this raises rather than corrupting memory.
        \"\"\"
        function $julia_name(args...)
            Base.error(\"\"\"
            FFI Safety Trap: cannot call '$julia_name'.

            It returns $c_return_type by value, and that type could not be
            mapped to Julia. Declaring the return as a boxed value would make
            Julia dereference the result as an object; declaring it void would
            leave the hidden return pointer unaccounted for. Both corrupt
            memory, so neither was emitted.

            If you need this function, give the type a mapping in
            replibuild.toml so it can be named.
            \"\"\")
        end
        """
        return (trap, [julia_name])
    end

    # Cstring returns get the shared policy (NULL → nothing, String copy,
    # [wrap.cstring_owned] free) — printf-family varargs like sqlite3_mprintf
    # return malloc'd buffers, so this is where the policy matters most.
    is_cstring_ret = julia_return_type == "Cstring"
    sig_return_type = is_cstring_ret ? "Union{String,Nothing}" : julia_return_type

    # Build fixed parameter signature
    fixed_sig_parts = ["$(n)::$(t)" for (n, t) in zip(fixed_param_names, fixed_julia_sig_types)]
    fixed_sig = join(fixed_sig_parts, ", ")

    # Build conversion code for fixed params
    fixed_conversion = ""
    fixed_ccall_names = String[]
    for (name, rhs) in zip(fixed_param_names, fixed_convert)
        if rhs !== nothing
            converted = "$(name)_c"
            push!(fixed_ccall_names, converted)
            fixed_conversion *= "    $converted = $rhs\n"
        else
            push!(fixed_ccall_names, name)
        end
    end

    # --- Base wrapper (fixed args only) ---
    # The callee is still variadic even when no varargs are passed, so the call
    # site must lower as a variadic foreigncall (trailing `;` in @ccall) — that
    # is what makes codegen set AL on x86-64 SysV instead of leaving garbage in it.
    # `var"…"` keeps the symbol position safe for any C identifier.
    fixed_atccall = join(["$(n)::$(t)" for (n, t) in zip(fixed_ccall_names, fixed_param_types)], ", ")

    # The call itself, for the fixed arguments `fixed` and the variadic tail
    # `va` (empty for the base wrapper). Three shapes: the Cstring policy, an
    # explicit sret for a record C returns through a hidden pointer that Julia's
    # own lowering would not pass (`sret`, from GeneratorC's BRANCH 0 decision:
    # `(; type, size, align)`, the buffer aligned by the wrapper when `align > 0`),
    # and the plain call. The sret buffer goes first, before the fixed arguments
    # and the `;`, exactly as the plain path's ccall places it.
    # Text among the arguments, the tail's (`va_text`) included, is held until
    # the characters are copied (`_text_arguments`).
    function call_lines(va::String, va_text::Vector{String}=String[])
        tail = isempty(va) ? ";" : "; $va"
        if is_cstring_ret
            call = "@ccall LIBRARY_PATH.var\"$mangled\"($fixed_atccall$tail)::Cstring"
            within = _within_call(call, vcat(_text_arguments(fixed_ccall_names, fixed_param_types), va_text), String[])
            within === nothing || return "    return " * within(c -> _cstring_block(c, cstring_free))
            return "    ptr = $call\n" * _cstring_policy_lines(cstring_free)
        elseif sret === nothing
            return "    return @ccall LIBRARY_PATH.var\"$mangled\"($fixed_atccall$tail)::$julia_return_type"
        end
        rt = String(sret.type)
        with_buf(buf) = join(filter(!isempty, ["$buf::Ptr{$rt}", fixed_atccall]), ", ") * tail
        if sret.align > 0
            mask = sret.align - 1
            return join(["    # `$rt` is $(sret.align)-byte aligned in C: the buffer must be too.",
                         "    ret_buf = Ref{NTuple{$(sret.size + mask), UInt8}}()",
                         "    GC.@preserve ret_buf begin",
                         "        ret_ptr = Ptr{$rt}((UInt(Base.unsafe_convert(Ptr{Cvoid}, ret_buf)) + $mask) & ~UInt($mask))",
                         "        @ccall LIBRARY_PATH.var\"$mangled\"($(with_buf("ret_ptr")))::Cvoid",
                         "        return unsafe_load(ret_ptr)",
                         "    end"], "\n")
        end
        return join(["    ret_buf = Ref($rt())",
                     "    GC.@preserve ret_buf begin",
                     "        @ccall LIBRARY_PATH.var\"$mangled\"($(with_buf("ret_buf")))::Cvoid",
                     "    end",
                     "    return ret_buf[]"], "\n")
    end

    doc = ""
    if generate_docs
        # chomp: the docstring must sit flush against `function` below. A blank
        # line between them detaches it and Julia drops the doc silently.
        doc = chomp("""
        \"\"\"
            $julia_name($fixed_sig) -> $sig_return_type

        Wrapper for variadic C function: `$demangled` (base call with fixed args only)
        \"\"\"
        """)
    end

    code *= """
    $doc
    function $julia_name($fixed_sig)::$sig_return_type
    $fixed_conversion$(call_lines(""))
    end

    """
    push!(export_names, julia_name)

    # --- Typed overloads ---
    for va_types in overloads
        # Build overload function name: fname_Type1_Type2 (Ptr{X} → PtrX)
        type_suffix = join(map(_vararg_name_part, va_types), "_")
        overload_name = "$(julia_name)_$(type_suffix)"

        # Build variadic parameter names and types
        va_param_names = ["va_$(i)" for i in 1:length(va_types)]
        # Signature takes the WIDENED type, the @ccall below keeps the DECLARED
        # one — see `_vararg_sig_type`. Splitting these is what makes the tail
        # as ergonomic as the fixed params without touching the ABI.
        va_sig_parts = ["$(n)::$(_vararg_sig_type(t))" for (n, t) in zip(va_param_names, va_types)]

        # Full signature = fixed + variadic
        all_sig_parts = vcat(fixed_sig_parts, va_sig_parts)
        all_sig = join(all_sig_parts, ", ")

        # @ccall varargs: everything after `;` is variadic, each with its own
        # declared type. Lowers to a variadic foreigncall, so AL is set correctly.
        # Where the result is text that may be one of them, a string is
        # converted first: the copy `@ccall` would make of a `SubString` has no
        # name to hold it by.
        va_conversion = ""
        va_ccall_names = map(zip(va_param_names, va_types)) do (n, t)
            is_cstring_ret && t == "Cstring" || return n
            va_conversion *= "    $(n)_c = Base.cconvert(Cstring, $n)\n"
            return "$(n)_c"
        end
        va_atccall = join(["$(n)::$(t)" for (n, t) in zip(va_ccall_names, va_types)], ", ")

        overload_doc = ""
        if generate_docs
            # chomp: see the note on the base wrapper's docstring above.
            overload_doc = chomp("""
            \"\"\"
                $overload_name($all_sig) -> $sig_return_type

            Typed variadic overload for: `$demangled`
            Variadic types: $(join(va_types, ", "))
            \"\"\"
            """)
        end

        code *= """
        $overload_doc
        function $overload_name($all_sig)::$sig_return_type
        $fixed_conversion$va_conversion$(call_lines(va_atccall, _text_arguments(va_ccall_names, va_types)))
        end

        """
        push!(export_names, overload_name)
    end

    return (code, export_names)
end

"""
Generate introspective wrapper module content using compilation metadata.
"""

