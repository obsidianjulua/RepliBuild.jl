# Wrapper/Utils/Introspection.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# Emitted introspection: `_dispatch_facts`, `DISPATCH_TIER`, the layout tables.

# =============================================================================
# DISPATCH INTROSPECTION + LAYOUT FACTS
# -----------------------------------------------------------------------------
# Both of these exist because twelve Hub consumers wrote them by hand first.
#
# `kernel_emits_llvmcall` — reach into the private `_TIER1_*` kernel, call
# `code_typed`, string-match "llvmcall" — appears in 12 consumer files, 11 of
# them byte-identical. They do that because `TIER1_FUNCTIONS` records what the
# generator INTENDED and the `@generated` kernel can demote at generation time,
# so nobody trusts the exported set. And `struct_size`/`meta_offset` — re-parsing
# `compilation_metadata.json` for facts the generator held while emitting —
# appears in four more. A helper written once is ergonomics; a helper written
# twelve times independently is a missing feature.
# =============================================================================

"""
    _dispatch_facts(func_chunks) -> (Dict{String,Symbol}, Dict{String,String})

Classify every emitted function by the tier it actually dispatches through, and
record the Tier-1 kernel each Tier-1 wrapper delegates to.

Read off the FINAL chunks (post-dedup, post-slice-emission), never off the
generator's own bookkeeping — the same discipline as `_tier1_emit_slices!` and
`_assert_cstring_policy`, and for the same reason: a table built from intent
agrees with the bug when intent and emission disagree.
"""
function _dispatch_facts(func_chunks; forwards = Pair{String,String}[])
    # An earlier name `_underscore_legacy_aliases` bound forwards to the new
    # name, whose chunk comes just before: it takes that tier and kernel, at
    # the place the method it replaced had.
    forwards_to = Dict{String,String}(forwards)
    tier = Dict{String,Symbol}()
    kernels = Dict{String,String}()
    unclassified = String[]
    current = ""
    body = IOBuffer()

    finish! = function ()
        isempty(current) && return
        b = String(take!(body))
        # A Tier-1 wrapper delegates to its kernel; the kernel itself carries
        # the llvmcall. Either shape means Tier 1 for the function in hand.
        km = match(r"\b(_TIER1_\w+)\(", b)
        k = km === nothing ? nothing : String(km.captures[1])
        fwd = get(forwards_to, current, nothing)
        if fwd !== nothing && occursin("return $(fwd)(", b) && haskey(tier, fwd)
            k = get(kernels, fwd, nothing)
        end
        t = if fwd !== nothing && occursin("return $(fwd)(", b) && haskey(tier, fwd)
            tier[fwd]
        elseif k !== nothing || occursin("Base.llvmcall(", b)
            :tier1
        # THREE Tier-2 spellings, because AOT has TWO emission shapes and they
        # are not variants of each other:
        #   1. `JITManager.invoke(...)`                    — JIT, any function
        #   2. `JITManager.invoke_aot_ptr(_FPTR_x[], …)`   — AOT, ordinary fn
        #   3. `ccall((:thunk_<mangled>, THUNKS_LIBRARY_PATH), …)`
        #                                                  — AOT, VIRTUAL method
        #
        # Shape 2 was `invoke_aot(THUNKS_HANDLE[], "…")` until eager thunk
        # resolution moved the lookup into `__init__`. Both spellings are matched:
        # `invoke_aot` still exists and is still correct for a caller that has a
        # handle and a name, and a wrapper generated before the change is a file
        # on someone's disk, not a thing that gets migrated.
        # Shape 3 is `GeneratorCpp.jl`'s AOT virtual-dispatch branch and has
        # always been here; `THUNKS_LIBRARY_PATH` is its tell. Shape 2 arrived
        # with `invoke_aot` and this classifier was never taught it, so every
        # AOT-dispatched ORDINARY function matched nothing, fell past the ccall
        # test as well, and was omitted from the table ENTIRELY rather than
        # landing in it wrongly. On a library with no virtual methods what
        # survived was whatever genuinely ccalls — which then read as a UNIFORM
        # Tier-3 wrapper, and `_dispatch_tier_chunk` replaced the whole
        # introspection API with a sentence claiming Tier 3 for a module that
        # was 4/5 thunks. llamacpp shipped that sentence over 2280 call sites.
        #
        # ORDER IS LOAD-BEARING: shape 3 contains `ccall((:`, so this branch
        # must precede the Tier-3 test or every AOT virtual method is filed as
        # a plain ccall. Deleting the `THUNKS_LIBRARY_PATH` term while "fixing"
        # shape 2 does exactly that, silently — test_introspection's AOT
        # fixture is the thing that refuses it.
        elseif occursin("JITManager.invoke(", b) ||
               occursin("JITManager.invoke_aot(", b) ||
               occursin("JITManager.invoke_aot_ptr(", b) ||
               occursin("THUNKS_LIBRARY_PATH", b)
            :tier2
        elseif occursin("ccall((:", b) || occursin("@ccall ", b)
            :tier3
        else
            # A chunk that NAMES the dispatch machinery and matched no branch
            # above means this classifier has fallen behind emission. Recorded
            # and raised after the walk. Keyed on `JITManager.`/`llvmcall`
            # rather than on `ccall`, because an ordinary helper may ccall libc
            # (`memcpy`, `free`) without dispatching to the wrapped library —
            # those, and pure-Julia helpers, correctly classify as nothing and
            # must not be flagged.
            (occursin("JITManager.", b) || occursin("llvmcall", b)) &&
                push!(unclassified, current)
            nothing
        end
        if t !== nothing
            # One Julia name can carry methods on DIFFERENT tiers — a Tier-1
            # primary plus a Tier-3 convenience overload is the common shape (48
            # names across 5 Hub packages: cglm 35, miniaudio 5, llamacpp 3, lz4
            # 3, imgui 2). A last-write-wins Dict answers confidently and
            # WRONGLY for those, which is the failure this whole surface exists
            # to remove. Record the disagreement instead.
            prior = get(tier, current, nothing)
            if prior === nothing
                tier[current] = t
                t === :tier1 && k !== nothing && (kernels[current] = k)
            elseif prior !== t
                tier[current] = :mixed
                delete!(kernels, current)   # no single kernel can answer for it
            elseif t === :tier1 && k !== nothing && !haskey(kernels, current)
                kernels[current] = k
            end
        end
        current = ""
    end

    for chunk in func_chunks, line in eachsplit(String(chunk), '\n')
        m = match(r"^(?:@generated\s+)?function\s+([A-Za-z_][A-Za-z0-9_!]*)\s*\(", line)
        if m !== nothing
            finish!()
            nm = String(m.captures[1])
            # The kernels are an implementation detail the consumer should never
            # have to name — that reach-in is exactly what this replaces.
            current = startswith(nm, "_TIER1_") ? "" : nm
            continue
        end
        isempty(current) || print(body, line, '\n')
        line == "end" && finish!()
    end
    finish!()

    # REFUSE rather than ship a table that is silently short. An omitted
    # function does not merely lose its own row — it can make the remainder
    # look uniform, and a uniform table is emitted as a SENTENCE asserting the
    # tier. That is how a wrong answer here becomes a wrapper that describes
    # itself falsely, so the incomplete case has to be louder than the wrong
    # one.
    if !isempty(unclassified)
        names = join(sort(unique(unclassified)), ", ")
        error("""
              _dispatch_facts could not classify $(length(unique(unclassified))) emitted function(s) \
              that call the dispatch machinery: $names

              A dispatch shape exists that this classifier does not recognise. Add it to
              the tier test — do NOT let these fall out of `DISPATCH_TIER`, because an
              incomplete table reads as uniform and makes the wrapper state a tier it
              does not use.
              """)
    end

    return (tier, kernels)
end

"""
Prepended to the dispatch section of any wrapper that has Tier-2 call sites.

Answers "what is `invoke_aot`?" at the one place the reader is guaranteed to be
standing when they ask it — their own generated wrapper — rather than in a docs
page they reach only after deciding to trust the tool.
"""
const _THUNK_NOTE = """
# ── What a thunk is ───────────────────────────────────────────────────────
# A Tier-2 call goes through a *thunk*: the `extern "C"` shim you would
# hand-write to call this C++ function from C, except RepliBuild generated it
# and compiled it for you. `ccall` cannot express a virtual dispatch, a
# by-value struct return, or a call that may throw — the thunk puts the
# arguments where the C++ ABI wants them, and makes the call.
#
# Thunks are written in RepliBuild's MLIR dialect and compiled from there:
# ahead of time into a companion `_thunks.so` (`[compile] aot_thunks = true`),
# or JIT-compiled when this module loads. Either way the marshalling was
# compiled in rather than decided per call — the cost is one extra call frame
# and an argument array. gdb steps into the generated thunk by file and line.

"""

"""
    _dispatch_tier_chunk(tier, kernels) -> String

Emit `DISPATCH_TIER` (what was emitted) and `dispatch_tier(f)` (what actually
runs). Generated inline, because a wrapper cannot depend on RepliBuild at
runtime.
"""
function _dispatch_tier_chunk(tier::Dict{String,Symbol}, kernels::Dict{String,String})::String
    isempty(tier) && return ""
    entries = join(("    :$(k) => :$(tier[k])," for k in sort(collect(keys(tier)))), "\n")

    # A UNIFORM TABLE IS A CONSTANT — emit a sentence, not 100 rows.
    #
    # `dispatch_tier` exists to answer "which tier does this go through?". When
    # every wrapped function has the same answer the question is already
    # answered, and the table is one fact repeated once per function: cjson with
    # slicing off emitted 100 rows of `=> :tier3` plus a lookup that could
    # return only `:tier3` or `:unknown`.
    #
    # Keyed on UNIFORMITY rather than on language, though for C the two coincide:
    # the C generator has no Tier-2 dispatch path at all (0 `JITManager.invoke`
    # across all 14 C packages), so C with `[wrap.tier1] enable = false` is
    # necessarily all-Tier-3. Gating on `language == :c` would also strip C++
    # wrappers, where a tier2/tier3 mix is real information. Uniformity asks the
    # question directly and stays correct if either generator gains a tier.
    #
    # Consequence, deliberate: a wrapper in this state has no `DISPATCH_TIER` and
    # no `dispatch_tier`. Consumers asserting `dispatch_tier(:f) === :tier1` get
    # an UndefVarError rather than a confident `:tier3` — louder, and those
    # assertions are stale by construction once a package is unbolted.
    # `isempty(kernels)` is load-bearing and NOT redundant with uniformity: a
    # wrapper whose table is uniformly `:tier1` still needs the probe, because
    # Tier 1 is the one tier whose emitted intent can disagree with what runs —
    # a missing slice file, an unresolvable declare or output-mode generation all
    # demote it to ccall. Gating on uniformity alone deleted `dispatch_tier` from
    # exactly the wrapper that most needs it; caught by test_introspection's
    # single-function all-tier1 fixture.
    tiers = unique(values(tier))

    # The first thing a C++ user meets in their own wrapper is `invoke_aot` at
    # every call site — `is_ccall_safe` routes anything not marked `noexcept` to
    # Tier 2, so a C++ module is mostly thunk calls. This is where that question
    # gets asked, so this is where it is answered. Emitted only when the wrapper
    # HAS Tier-2 call sites; a pure-ccall wrapper never mentions thunks.
    note = (:tier2 in tiers || :mixed in tiers) ? _THUNK_NOTE : ""

    if isempty(kernels) && length(tiers) == 1
        only_tier = first(tiers)
        return """
        $note# ── Dispatch ──────────────────────────────────────────────────────────────
        # Every function in this module dispatches through $(only_tier === :tier3 ?
            "Tier 3 (`ccall` straight into the library)" :
            (only_tier === :tier2 ? "Tier 2 (MLIR thunk)" : "Tier 1 (sliced `llvmcall`)")).
        # No `DISPATCH_TIER` table and no `dispatch_tier` probe are emitted: with a
        # single possible answer there is nothing to look up. A mixed-tier wrapper
        # emits both.

        """
    end

    # NO TIER-1 KERNELS ⇒ NO TIER-1 MACHINERY. Everything below the table exists
    # to answer "did this kernel's @generated body actually splice llvmcall, or
    # did it demote?" — a question with no referent when no kernel was emitted.
    # Without this branch a `[wrap.tier1] enable = false` wrapper still shipped an
    # empty `_TIER1_KERNEL`, a `code_typed` probe that could never fire, and a
    # docstring about bitcode slices.
    #
    # The emitted table is the whole truth here, so `dispatch_tier` is a lookup.
    # It also drops the output-mode `:deferred` guard, deliberately: that guard
    # exists because probing a Tier-1 kernel FORCES generation and would freeze a
    # worker's answer into the pkgimage. With nothing to probe the answer is
    # static, so `const T = dispatch_tier(:f)` at module scope is now safe and
    # correct — a behavioural difference between tier1-on and tier1-off wrappers,
    # and the tier1-off one is the stronger guarantee.
    if isempty(kernels)
        return """
        $note# ── Dispatch introspection ────────────────────────────────────────────────
        # What the generator emitted for each function. Tier 2 is an MLIR thunk,
        # Tier 3 a plain ccall. This wrapper has no Tier-1 (sliced) call sites, so
        # the table is exhaustive and needs no runtime probe.
        const DISPATCH_TIER = Dict{Symbol,Symbol}(
        $entries
        )

        \"\"\"
            dispatch_tier(f) -> Symbol

        Which tier `f` dispatches through: `:tier2` (MLIR thunk), `:tier3`
        (`ccall`), or `:unknown` for a name this module did not wrap. Accepts the
        function or its `Symbol`.

        This wrapper was generated with per-function bitcode slicing disabled, so
        no call site can demote at runtime and this is a plain lookup — unlike a
        Tier-1-enabled wrapper, where the answer must be probed and is refused
        during precompilation.
        \"\"\"
        function dispatch_tier(f)
            # Every Base name qualified: this module's namespace belongs to the
            # LIBRARY, which is free to export `get`, `nameof`, `string`…
            name = f isa Symbol ? f : Base.nameof(f)
            return Base.get(DISPATCH_TIER, name, :unknown)
        end

        """
    end

    kentries = join(("    :$(k) => :$(kernels[k])," for k in sort(collect(keys(kernels)))), "\n")

    return """
    # ── Dispatch introspection ────────────────────────────────────────────────
    # What the generator EMITTED for each function. Tier 1 is `Base.llvmcall` on
    # a per-function bitcode slice, Tier 2 an MLIR thunk, Tier 3 a plain ccall.
    const DISPATCH_TIER = Dict{Symbol,Symbol}(
    $entries
    )

    # Tier-1 wrappers delegate to these `@generated` kernels. Private: ask
    # `dispatch_tier` instead of naming one.
    const _TIER1_KERNEL = Dict{Symbol,Symbol}(
    $kentries
    )

    \"\"\"
        dispatch_tier(f) -> Symbol

    Which tier `f` **actually** dispatches through right now: `:tier1`
    (`Base.llvmcall` on a bitcode slice), `:tier2` (MLIR thunk), `:tier3`
    (`ccall`), `:unknown` for a name this module did not wrap, or `:mixed` when
    this name carries methods on more than one tier — typically a Tier-1 primary
    plus a Tier-3 convenience overload, where no single answer is true. Ask
    about a name that resolves to one method, or read the emitted source.

    Differs from `DISPATCH_TIER[nameof(f)]`, which is what the generator emitted.
    The two disagree exactly when a Tier-1 kernel demotes — a missing `slices/`
    directory, an unresolvable declare, or generation inside a precompile worker
    — and the demoted answer is the honest one, because that is the code that
    will run. Accepts the function or its `Symbol`.

    Answering for a Tier-1 function forces its kernel to generate — that is what
    makes the answer real rather than declared, and it is also why this is **not
    a read-only call**.

    Returns `:deferred` during precompilation and refuses to probe. A Tier-1
    kernel generating inside a precompile worker deliberately splices its `ccall`
    body, so an answer taken there would describe the worker and not the session
    that runs: `const T = dispatch_tier(:f)` at module scope would freeze
    `:tier3` into the pkgimage for a function that re-generates to `llvmcall` on
    load. **Ask at runtime**, in the session whose behaviour you care about.
    \"\"\"
    function dispatch_tier(f)
        # OUTPUT MODE: refuse, do not probe. Two reasons, both measured.
        # (1) The answer would be frozen and WRONG — a Tier-1 kernel generating
        #     inside a precompile worker deliberately splices its ccall body, so
        #     `const T = dispatch_tier(:f)` at module scope bakes :tier3 into the
        #     pkgimage while the same function re-generates to llvmcall in the
        #     next session. Verified with an observer/control package pair.
        # (2) Probing FORCES that generation. This function looks read-only and
        #     is not; making it inert here keeps an introspection call from
        #     having any effect on the code that ships.
        # `ccall` is syntax, not a binding — it cannot be shadowed and must not
        # be qualified. Same spelling the Tier-1 kernels already use.
        ccall(:jl_generating_output, Cint, ()) == 1 && return :deferred
        # Every Base name here is qualified: this module's namespace belongs to
        # the LIBRARY, which is free to export `get`, `string`, `methods`… (see
        # _assert_base_calls_qualified — llama.cpp already takes `error`, `all`,
        # `stat` and `symlink`).
        name = f isa Symbol ? f : Base.nameof(f)
        t = Base.get(DISPATCH_TIER, name, :unknown)
        t === :tier1 || return t
        kern = Base.get(_TIER1_KERNEL, name, nothing)
        kern === nothing && return :tier1
        fn = Base.getfield(@__MODULE__, kern)
        ms = Base.collect(Base.methods(fn))
        Base.isempty(ms) && return :tier1
        ct = try
            Base.code_typed(fn, Base.tuple_type_tail(ms[1].sig))
        catch
            return :tier1
        end
        return (!Base.isempty(ct) && Base.occursin("llvmcall", Base.string(ct))) ? :tier1 : :tier3
    end

    """
end

"""
    _layout_chunk(dwarf_structs, emitted_names, sanitize) -> String

Emit the byte sizes and member offsets the generator read from DWARF, for the
types this module actually declares. `member_type(member)` is the definition of
a member's type, asked for an anonymous member's names.

Scoped to `emitted_names` on purpose: a struct the wrapper never declared is not
something a caller can name, and llama.cpp's metadata carries 2864 of them
(mostly libstdc++ internals).

**`sanitize` must be the caller's OWN type-name sanitizer** — the one that
produced the emitted struct names — not a re-implementation. The first version
of this re-derived the spelling with a generic `[^A-Za-z0-9_] => "_"`, which
differs from both generators on any templated or scoped name: they collapse
`_+` and trim, so `ImChunkStream<ImGuiTableSettings>` emits as
`ImChunkStream_ImGuiTableSettings` while the generic rule yields a trailing
underscore. The mismatch failed the `emitted_names` gate and dropped the type
SILENTLY — 100 of imgui's 262 declared structs, 29 of tinyxml2's 42, i.e.
precisely the templated types whose size a caller cannot compute any other way.
"""
function _layout_chunk(dwarf_structs, emitted_names, sanitize;
                       aliases::AbstractVector{<:Pair} = Pair{String,String}[],
                       field_name::Union{Nothing,Function} = nothing,
                       fields::AbstractDict = Dict{String,Set{String}}(),
                       member_keys::AbstractDict = Dict{String,Dict{String,String}}(),
                       member_type::Union{Nothing,Function} = nothing,
                       sized::AbstractDict = Dict{String,Int}())::String
    _num(v) = v isa Integer ? Int(v) :
        (let s = string(v); startswith(s, "0x") ? parse(Int, s[3:end], base=16) : parse(Int, s) end)

    sizes = String[]
    offsets = String[]
    # Per struct, the C spelling of each member whose field Julia names
    # differently, and that field (`type` => `type_`): see `member_key` below.
    c_names = String[]
    alias_c_names = String[]
    # A class-nested type's qualified name (`_nested_type_aliases`) keys the
    # same facts, after the names the tables always had.
    alias_of = Dict{String,Vector{String}}()
    for (alias, name) in aliases
        push!(get!(() -> String[], alias_of, String(name)), String(alias))
    end
    alias_sizes = String[]
    alias_offsets = String[]
    for key in sort(collect(keys(dwarf_structs)))
        info = dwarf_structs[key]
        info isa AbstractDict || continue
        name = String(sanitize(String(key)))
        name in emitted_names || continue
        bs = try _num(get(info, "byte_size", 0)) catch; 0 end
        bs > 0 || continue
        push!(sizes, "    :$(name) => $(bs),")
        for a in get(alias_of, name, String[])
            push!(alias_sizes, "    :$(a) => $(bs),")
        end

        members = String[]
        own_keys = Set{String}()
        spelled = Tuple{String,String,Int}[]     # (C spelling, field, offset)
        struct_fields = get(fields, name, nothing)
        for m in get(info, "members", [])
            m isa AbstractDict || continue
            raw = String(get(m, "name", ""))
            isempty(raw) && continue
            # Member names come from DWARF and are NOT all Julia identifiers:
            # a polymorphic class carries a synthesized `_vptr$Class`, and `$`
            # in a `const` Dict literal is interpolation — `UndefVarError: $`
            # at module load, taking the whole wrapper with it. (The existing
            # `getproperty` branches emit the same raw name, but inside a
            # function body, so it only bites the caller who asks for that
            # field. This table is evaluated eagerly, so it must be clean.)
            mn = _sanitize_type_name_for_layout(raw)
            # The key is the name the struct gives the member (2026-12-06).
            # A struct of fields names it through the generator's own
            # identifier function (`field_name`: C's `type` is the field
            # `type_`), and this table used to key the C spelling, so
            # `member_offset(:cJSON, :type_)` was refused for the field
            # `fieldnames` shows. The C spelling stays a key of the same
            # offset: it worked up to 4.6.1. A byte blob reads its members
            # at the C spelling, and keeps it: the field name counts only
            # where the emitted struct has that field.
            key = mn
            if field_name !== nothing && struct_fields !== nothing
                f = String(field_name(replace(raw, '$' => '_')))
                f in struct_fields && !(f in own_keys) && (key = f)
            end
            # A byte blob has one field, `_data`: its members are keyed by the
            # names its accessors answer (`_blob_member_name`), which is the C
            # spelling wherever that is a symbol, so only a member like
            # `_vptr$_Base` (`_vptr_Base`; the C spelling `_vptr__Base` stays a
            # key below) moves.
            let k = get(get(member_keys, name, Dict{String,String}()), raw, nothing)
                k === nothing || k in own_keys || (key = k)
            end
            (isempty(key) || !(isletter(key[1]) || key[1] == '_')) && continue
            off = try _num(get(m, "offset", -1)) catch; -1 end
            off < 0 && continue
            key in own_keys && continue
            push!(own_keys, key)
            push!(members, ":$(key) => $(off)")
            key == mn || push!(spelled, (mn, key, off))
            # A blob's accessors take the field's name too (`_member_respellings`).
            if haskey(member_keys, name) && field_name !== nothing
                f = String(field_name(replace(raw, '$' => '_')))
                f in (key, mn) || push!(spelled, (f, key, off))
            end
        end
        # The names an anonymous member puts in this record (`_exposed_members`),
        # where C's `offsetof` finds them. A name the record has itself is its own.
        for m in (member_type === nothing ? () : get(info, "members", []))
            (m isa AbstractDict && get(m, "anonymous_member", false) == true) || continue
            at = try _num(get(m, "offset", -1)) catch; -1 end
            at < 0 && continue
            for (raw, off) in _exposed_members(member_type(m), member_type)
                key = _sanitize_type_name_for_layout(raw)
                (off < 0 || isempty(key) || !(isletter(key[1]) || key[1] == '_')) && continue
                (key in own_keys || any(s -> s[1] == key, spelled) || key in ("true", "false")) && continue
                push!(own_keys, key)
                push!(members, ":$(key) => $(at + off)")
                f = field_name === nothing ? key : String(field_name(replace(raw, '$' => '_')))
                f == key || push!(spelled, (f, key, at + off))
            end
        end
        # The other spellings, after the struct's own names; never one that is
        # also a field's name, nor one `:` would read as a Bool.
        renamed = String[]
        for (c, f, off) in spelled
            (isempty(c) || !(isletter(c[1]) || c[1] == '_')) && continue
            (c in own_keys || c in ("true", "false")) && continue
            # Another member's field (`a_b`, inherited, beside this `a__b`).
            c != f && struct_fields !== nothing && c in struct_fields && continue
            push!(own_keys, c)
            push!(members, ":$(c) => $(off)")
            push!(renamed, ":$(c) => :$(f)")
        end
        isempty(members) || push!(offsets, "    :$(name) => Dict{Symbol,Int}($(join(members, ", "))),")
        isempty(renamed) || push!(c_names, "    :$(name) => Dict{Symbol,Symbol}($(join(renamed, ", "))),")
        if !isempty(members)
            for a in get(alias_of, name, String[])
                push!(alias_offsets, "    :$(a) => Dict{Symbol,Int}($(join(members, ", "))),")
                isempty(renamed) ||
                    push!(alias_c_names, "    :$(a) => Dict{Symbol,Symbol}($(join(renamed, ", "))),")
            end
        end
    end
    # A type the module only points at, whose size the build read
    # (`_sized_placeholders`): what a caller allocates.
    for name in sort!(collect(String.(keys(sized))))
        push!(sizes, "    :$(name) => $(sized[name]),")
    end
    isempty(sizes) && return ""
    append!(sizes, sort!(alias_sizes))
    append!(offsets, sort!(alias_offsets))
    append!(c_names, sort!(alias_c_names))

    # Where a member's field has another name than its C spelling, the table
    # of those spellings, and an error that lists the names the struct has.
    # Without one, the text is what it always was.
    c_names_table = isempty(c_names) ? "" : """

    # Members whose Julia field is not their C name (C's `type` is the field
    # `type_`). STRUCT_OFFSETS has both names, and `member_offset` takes both.
    const STRUCT_MEMBER_C_NAMES = Dict{Symbol,Dict{Symbol,Symbol}}(
    $(join(c_names, "\n"))
    )
    """
    members_listed = isempty(c_names) ?
        "Base.join(Base.sort(Base.string.(Base.keys(ms))), \", \")" :
        "Base.join(Base.sort(Base.string.(Base.setdiff(Base.keys(ms), Base.keys(Base.get(STRUCT_MEMBER_C_NAMES, s, Base.Dict{Symbol,Symbol}()))))), \", \")"
    member_doc = isempty(c_names) ? "" : """

    `member` is the field's name; a member's C name works too where Julia
    names the field differently (`STRUCT_MEMBER_C_NAMES`).
    """

    return """
    # ── Layout facts (from DWARF, as emitted) ────────────────────────────────
    # The sizes and offsets this module was generated from. Exposed because
    # callers need them for the cases the type system cannot cover — stack
    # space for an in-place constructor, and reading a member through an opaque
    # pointer the API hands back as `Ptr{Cvoid}`. Previously every consumer
    # re-parsed `compilation_metadata.json` to recover them.
    const STRUCT_SIZES = Dict{Symbol,Int}(
    $(join(sizes, "\n"))
    )

    const STRUCT_OFFSETS = Dict{Symbol,Dict{Symbol,Int}}(
    $(join(offsets, "\n"))
    )
    $(c_names_table)
    \"\"\"
        struct_size(name) -> Int

    Byte size of a wrapped struct, as DWARF reported it. Throws for an unknown
    name rather than returning 0, which would silently under-allocate.
    \"\"\"
    function struct_size(name)
        s = Base.Symbol(name)
        Base.haskey(STRUCT_SIZES, s) || Base.error(Base.string(
            "struct_size: no layout for ", s, ". ",
            Base.length(STRUCT_SIZES), " struct(s) known; see STRUCT_SIZES."))
        return STRUCT_SIZES[s]
    end

    \"\"\"
        member_offset(name, member) -> Int

    Byte offset of `member` within a wrapped struct. For structs with named
    Julia fields prefer `getproperty`; this is for reading through a raw pointer.
    $(member_doc)\"\"\"
    function member_offset(name, member)
        s = Base.Symbol(name); m = Base.Symbol(member)
        Base.haskey(STRUCT_OFFSETS, s) || Base.error(Base.string(
            "member_offset: no layout for ", s, "."))
        ms = STRUCT_OFFSETS[s]
        Base.haskey(ms, m) || Base.error(Base.string(
            "member_offset: ", s, " has no member ", m, ". Members: ",
            $(members_listed)))
        return ms[m]
    end

    """
end

# Layout keys come from DWARF and carry C++ spellings; the emitted Julia type
# name is what a caller can actually name, so the table is keyed on that.
_sanitize_type_name_for_layout(s::AbstractString) =
    replace(String(s), r"[^A-Za-z0-9_]" => "_")
