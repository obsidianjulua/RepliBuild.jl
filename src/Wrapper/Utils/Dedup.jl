# Wrapper/Utils/Dedup.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# One method per dispatch signature: `_dedup_method_chunks`, names two C++
# functions would share, the forwarders for old underscore names.

# =============================================================================
# DUPLICATE-METHOD DEDUPLICATION (package-precompilation safety)
# -----------------------------------------------------------------------------
# Distinct C++ symbols can collapse to the SAME Julia function name and
# argument signature: destructor D1/D2 pairs both become `X_destroy_X(this)`
# (D0 is `X_delete_X`, its own name since 2026-11-14),
# and overloads whose parameter types all map to `::Any` (e.g. a const char*
# and a std::string_view overload) become textually identical methods. At
# script include() that is a benign last-definition-wins warning — but under
# PACKAGE PRECOMPILATION method overwriting is a hard ERROR, so a generated
# wrapper vendored into a package would refuse to precompile (found live
# vendoring the box2d wrapper, 2026-07-19).
#
# The fix preserves include()'s observable semantics exactly: keep the LAST
# definition of each colliding signature and drop the earlier ones (with
# their docstrings, since a chunk is docstring + definition).
# =============================================================================

"""
    _dtor_variant_group(mangled) -> Union{String,Nothing}

The class prefix of an Itanium destructor symbol (`_ZN4ggml3cpu17extra_buffer_typeD2Ev`
→ `_ZN4ggml3cpu17extra_buffer_type`), or `nothing` if this is not one.

D0/D1/D2 are the deleting / complete-object / base-object variants of ONE
destructor. They are distinct symbols with distinct addresses, so the dedup
sees them as distinct C++ entry points. D1 and D2 collapse to one Julia method
(`<X>_destroy_<X>`) by construction, and dropping the extra is exactly right;
D0 has its own name since 2026-11-14 (`<X>_delete_<X>`, `_is_deleting_destructor`)
and never collides. Grouping them out is what lets the drop report name the
cases that are NOT expected.
"""
function _dtor_variant_group(mangled::AbstractString)
    m = match(r"^(.*?)D[0-2]Ev$", mangled)
    m === nothing ? nothing : m.captures[1]
end

"""
    _is_deleting_destructor(mangled) -> Bool

Whether `mangled` is an Itanium deleting destructor (`…D0Ev`): the variant the
vtable holds for `delete p`, which runs `~X()` and then the class's
`operator delete`. MinGW mangles the same way, so the rule holds on Windows by
the symbol; MSVC's scalar deleting destructors never reach this code.
"""
_is_deleting_destructor(mangled::AbstractString) = occursin(r"D0Ev$", mangled)

"""
    _dedup_method_chunks(chunks) -> Vector{String}

Drop emitted chunks any of whose `function` signatures is redefined by a LATER
chunk, so the generated module contains exactly one definition per dispatch
signature. Required for the wrapper to precompile inside a package.

A chunk is one C++ function's wrapper and may define several Julia functions
(`f` and `f_ptr` for a C string return, `f` and `f_held` for an array). It is
dropped whole when ANY of them is taken, not only when all are: kept for the
ones that are free, it defines the taken one a second time, and the final
guard (`_assert_no_duplicate_methods`) then refuses the whole wrapper. ROOT's
Core was refused for exactly one such pair (`TDataType::GetTypeName()`, which
returns a `TString`, beside the static `GetTypeName(EDataType)`, which returns
a C string and so brings `_ptr`). The siblings of a dropped function go with
it: `f_ptr` beside an `f` that calls another C++ function would be worse than
neither.

**Two different C++ names are never a pick** (2026-12-12). Where the chunks
defining one signature come from functions the derivation itself named alike
(no `[wrap.rename]` chose the name) and their C++ names differ (`_NamePlan`'s
`identity`: `ns::f` against a global `ns_f`, `C::get<bool>` against
`C::get_bool`, `end` against `end_`), the name is the function's whose own
C++ spelling it is, the one with the fewest runs of punctuation in its
qualified name (`_punctuation_runs`: the global `ns_f`, the member
`get_bool`); the others are dropped and a `wrap:` line names them. Where the
fewest is shared, every one is dropped: a Julia caller of that name could
mean either. Overloads of one C++ name, its `const`
twin, its destructor variants and its default-argument entry points share an
identity and are deduplicated as before.

**Two functions that read their arguments as different C++ types are never
one method** (`distinct(lost, kept)`, by mangled symbol; the default answers
`false`, which is the dedup as it was). A position spelled `::Any` takes
anything, so the function kept would be given what a caller meant for the
other and read it as its own type: tinygltf's `Value(const Array&)` was kept
for `Value(const Object&)`, and a `std::map` was read as a `std::vector`
(2026-12-11). There neither is bound under the shared signature: the chunk
that claimed it goes too, with every chunk it took a signature from, and one
`wrap:` line names them (`describe` gives each symbol's spelling there). A
trap stub is not asked: it calls nothing.

**Members of different classes are refused by symbol, before the rest**
(`refuse`: symbol => the C++ functions to name, 2026-12-12). The overload
prediction makes such members' receivers strict, each its own class's
object (`_receiver_collision_groups`), so they are no longer one signature
and reach no rule here. Those whose objects that cannot tell apart (a class
with no Julia type, two classes spelled alike) are in `refuse`: each
signature their chunks define is bound by none of them and gets one stub
naming every member of the set, unless a function still bound defines it.
This runs before the name rule because the name rule picks a keeper by
spelling, and between members of two classes either keeper runs on the
other class's objects; and before `distinct`, which compares only the
chunks that collide, where a lone untyped receiver collides with nothing.

**Which rule runs first** (2026-12-12). After `refuse`,
`_refuse_shared_names!` decides between DIFFERENT C++ names before
anything else, and the chunks it leaves
out claim nothing and collide with nothing (`keep[i] || continue` in the
walk below). Only then is `distinct` asked, and only of the chunks left: a
function the name rule left out cannot turn the function that kept the
name into a refusal stub, and a signature the name rule refused whole has
no claim left, so it gets no second stub. A forwarder of an earlier name
(`_underscore_legacy_aliases`, "The earlier name of …") carries no
`Mangled symbol` line, so `_chunk_mangled_symbol` reads it as no function
and `distinct` is never true for it: it forwards to one function, and is
written only where its signature is free.
"""
function _dedup_method_chunks(chunks::Vector{String}; distinct = (_, _) -> false, describe = identity,
                              refuse = Dict{String,Vector{String}}())
    seen = Set{String}()
    keep = trues(length(chunks))
    # Refused before anything else (`refuse`, by symbol): each signature such
    # a chunk defines is bound to none of the symbols it names.
    refused_first = Dict{String,Set{String}}()
    if !isempty(refuse)
        for i in eachindex(chunks)
            group = get(refuse, _chunk_mangled_symbol(chunks[i]), nothing)
            group === nothing && continue
            keep[i] = false
            for k in unique(_method_sig_keys(chunks[i]))
                union!(get!(() -> Set{String}(), refused_first, k), String.(group))
            end
        end
    end
    _refuse_shared_names!(keep, chunks)
    # Which chunk claimed each signature, so a drop can name what shadowed it.
    claimed_by = Dict{String,String}()
    claimed_at = Dict{String,Int}()
    dropped = Tuple{String,String,String}[]   # (signature, dropped symbol, kept symbol)
    dropped_at = Tuple{Int,Int}[]             # (dropped chunk, claiming chunk), beside `dropped`
    # A trap stub (a function the generator refuses to call, see
    # `_is_trap_chunk`) never claims a signature ahead of a callable definition,
    # wherever the two sit. pugixml's `child(const char*)` and
    # `child(std::string_view)` both become `(this::Any, arg::Any)`; the
    # string_view one is last and is a trap, and last-definition-wins would make
    # the working overload unreachable for a function that cannot be called
    # anyway. Callables are claimed first, traps only fill what is left; among
    # callables, and among traps, the last definition still wins.
    order = vcat([i for i in length(chunks):-1:1 if !_is_trap_chunk(chunks[i])],
                 [i for i in length(chunks):-1:1 if _is_trap_chunk(chunks[i])])
    for i in order
        keep[i] || continue
        ks = _method_sig_keys(chunks[i])
        isempty(ks) && continue
        taken = [k for k in ks if k in seen]
        if !isempty(taken)
            keep[i] = false
            sym = _chunk_mangled_symbol(chunks[i])
            for k in taken
                push!(dropped, (k, sym, get(claimed_by, k, "?")))
                push!(dropped_at, (i, get(claimed_at, k, 0)))
            end
        else
            union!(seen, ks)
            sym = _chunk_mangled_symbol(chunks[i])
            for k in ks
                get!(claimed_by, k, sym)
                get!(claimed_at, k, i)
            end
        end
    end
    # A claim that stood for a function reading its arguments as another type
    # is refused, and so is everything it took a signature from.
    refused_claims = Set{Int}()
    for (j, (_, lost, kept)) in enumerate(dropped)
        (i, c) = dropped_at[j]
        (c == 0 || lost == kept || _is_trap_chunk(chunks[i]) || _is_trap_chunk(chunks[c])) && continue
        distinct(lost, kept) && push!(refused_claims, c)
    end
    refused = Dict{String,Set{String}}()      # signature => every symbol none of which is bound
    if !isempty(refused_claims)
        still = Int[]
        for (j, (sig, lost, kept)) in enumerate(dropped)
            if dropped_at[j][2] in refused_claims
                union!(get!(() -> Set{String}(), refused, sig), (lost, kept))
            else
                push!(still, j)
            end
        end
        dropped = dropped[still]
        for c in refused_claims
            keep[c] = false
        end
    end
    # A signature refused first is named with the rest, and gets its stub
    # unless a function still bound defines it (a callable is never shadowed
    # by a stub, as below).
    reported = copy(refused)
    for k in sort!(collect(keys(refused_first)))
        union!(get!(() -> Set{String}(), reported, k), refused_first[k])
        (k in seen && !haskey(refused, k) &&
         any(i -> keep[i] && k in _method_sig_keys(chunks[i]), eachindex(chunks))) && continue
        union!(get!(() -> Set{String}(), refused, k), refused_first[k])
    end
    if !isempty(reported)
        n = length(union(values(reported)...))
        io = IOBuffer()
        print(io, "  wrap: $n C++ function(s) read their arguments as different C++ types where Julia ",
                  "cannot tell the arguments apart, so none of them is bound under the shared signature ",
                  "(a call there raises an error naming them; [wrap.rename] on a symbol gives it a name of its own):")
        for sig in sort!(collect(keys(reported)))
            print(io, "\n    ", sig, ": ", join(sort!([String(describe(s)) for s in reported[sig]]), "; "))
        end
        println(String(take!(io)))
    end
    stubs = String[_overload_refusal_stub(sig, sort!([String(describe(s)) for s in refused[sig]]),
                                          sort!(collect(refused[sig])))
                   for sig in sort!(collect(keys(refused)))]
    if !isempty(dropped)
        # Naming the losers is the point. The count alone cannot distinguish a
        # destructor-variant drop — where dropping the extras is exactly right —
        # from an ::Any-collapsed overload pair, where a DISTINCT C++ entry point
        # became unreachable and only the symbol names show it (imgui's
        # `TreeNode(const char*, const char*, ...)` losing to the `void const*`
        # form: same `(Any, Any)` signature, different function).
        #
        # But naming all of them in one line does not survive contact with a real
        # C++ library: llamacpp drops 234, and 12 mangled-symbol pairs joined with
        # ", " is a multi-kilobyte single line that the terminal wraps into an
        # unreadable block — the four `build_attn` collapses that actually matter
        # are buried among destructor variants. So: partition first, name only the
        # class that carries signal, one entry per line.
        #
        # Two benign shapes. Same symbol on both sides means one C++ entry point
        # emitted two chunks. Different D0/D1/D2 variants of one class are the
        # Itanium destructor set — distinct symbols, one Julia method by
        # construction (see `_dtor_variant_group`).
        benign(lost, kept) = lost == kept ||
            (let g = _dtor_variant_group(lost)
                 g !== nothing && g == _dtor_variant_group(kept)
             end)
        collapsed = [d for d in dropped if !benign(d[2], d[3])]
        n_benign = length(dropped) - length(collapsed)

        io = IOBuffer()
        print(io, "wrap: dropped $(length(dropped)) duplicate method definition(s) — ",
                  "identical Julia name+signature from distinct C++ symbols; ",
                  "last definition kept (precompilation-safe).")
        n_benign > 0 && print(io, "\n  $n_benign destructor/alias variant(s) — expected, one Julia method by construction.")
        if !isempty(collapsed)
            print(io, "\n  $(length(collapsed)) distinct C++ entry point(s) collapsed to one Julia signature — ",
                      "these are now UNREACHABLE:")
            for (sig, lost, kept) in first(collapsed, 6)
                print(io, "\n    ", sig, "\n      lost ", lost, "\n      kept ", kept)
            end
            length(collapsed) > 6 && print(io, "\n    … +$(length(collapsed) - 6) more")
        end
        @info String(take!(io))
    end
    return vcat(chunks[keep], stubs)
end

"""
    _overload_refusal_stub(sig, spellings, symbols; before = "") -> String

The method a signature `_dedup_method_chunks` binds to no function gets
instead: it raises, naming the C++ functions that share it (`spellings`) and
how to call each (`[wrap.rename]` on its symbol). Written from the signature
key (`name(type,…)`), with arguments `arg1`, `arg2`, …. A trap stub
(`_is_trap_chunk`): it calls nothing, unless `before`, the lines of its body ahead
of the error, finds the function an argument is for (`_container_overlap_stubs`).
"""
function _overload_refusal_stub(sig::AbstractString, spellings, symbols; before::AbstractString = "")
    m = match(r"^([^(]+)\((.*)\)$", sig)
    name = String(m.captures[1])
    types = isempty(m.captures[2]) ? String[] : String[strip(t) for t in _split_toplevel_commas(m.captures[2])]
    args = join(("arg$(i)::$(t)" for (i, t) in enumerate(types)), ", ")
    msg = "FFI Safety Trap: cannot call '$name' with these arguments. They are taken by " *
          "$(length(spellings)) C++ functions that read them as different types, and Julia cannot tell " *
          "which one an argument is for: " * join(spellings, "; ") * ". None of them is called. " *
          "To call one, give it a name of its own with [wrap.rename] on its symbol (" * join(symbols, ", ") * ")."
    return "# The C++ functions of this signature read their arguments as different types: none is bound\n" *
           "# (`_dedup_method_chunks`).\n" *
           "function $name($args)\n$(before)    Base.error($(repr(msg)))\nend\n\n"
end

# How much punctuation a qualified C++ name (no parameter list) took to become
# a Julia name: its maximal runs of characters that are not an identifier's
# (`::`, `<`, `>`, `,`, a space, `*`, `&`). `ns_f` 0, `ns::f` 1, `C::get_bool`
# 1, `C::get<bool>` 3. Depends on the name alone, so on no order.
_punctuation_runs(id::AbstractString) = count(_ -> true, eachmatch(r"[^A-Za-z0-9_]+", id))

# `_dedup_method_chunks`' first step, for a signature two different C++ names
# were derived to: the function whose own C++ spelling the Julia name is keeps
# it, and the others are marked out of `keep`; when no one function is that,
# all are. The principle of `_function_name_plan`'s underscore rule (the
# function the shared name spells keeps it), measured on the whole qualified
# name: `ns_f` beside `ns::f`, `C::get_bool` beside `C::get<bool>`.
function _refuse_shared_names!(keep::BitVector, chunks::Vector{String})
    plan = _NAME_PLAN[]
    plan === nothing && return keep
    by_key = Dict{String,Vector{Int}}()
    for i in eachindex(chunks)
        for k in unique(_method_sig_keys(chunks[i]))
            push!(get!(() -> Int[], by_key, k), i)
        end
    end
    refused = Tuple{String,Vector{Tuple{String,String}}}[]   # (signature, [(symbol, C++ name)])
    kept_by = Tuple{String,String,Vector{Tuple{String,String}}}[]   # (signature, owner, [left out])
    for k in sort!(collect(keys(by_key)))
        idx = by_key[k]
        length(idx) >= 2 || continue
        name = String(first(split(k, '('; limit = 2)))
        members = Tuple{Int,String,String}[]
        for i in idx
            sym = _chunk_mangled_symbol(chunks[i])
            id = get(plan.identity, sym, nothing)
            (id === nothing || !(name in get(plan.bound, sym, ()))) && continue
            push!(members, (i, sym, id))
        end
        ids = unique(m[3] for m in members)
        length(ids) >= 2 || continue
        # The name is the function's whose own C++ spelling it is: the one whose
        # name took the least punctuation to become it (`_punctuation_runs`),
        # where exactly one has the least. A tie is refused whole.
        runs = Dict(id => _punctuation_runs(id) for id in ids)
        least = minimum(values(runs))
        owners = [id for id in ids if runs[id] == least]
        if length(owners) == 1
            owner = only(owners)
            for (i, _, id) in members
                id == owner || (keep[i] = false)
            end
            push!(kept_by, (k, owner, sort!(unique([(m[2], m[3]) for m in members if m[3] != owner]))))
            continue
        end
        for (i, _, _) in members
            keep[i] = false
        end
        push!(refused, (k, sort!(unique([(m[2], m[3]) for m in members]))))
    end
    if !isempty(kept_by)
        io = IOBuffer()
        print(io, "wrap: $(length(kept_by)) Julia signature(s) kept by the C++ function whose own spelling ",
                  "the name is; the other functions named to them are left out ([wrap.rename] on a ",
                  "mangled symbol gives one a name of its own):")
        for (sig, owner, ms) in kept_by
            print(io, "\n    ", sig, " is `", owner, "`")
            for (sym, id) in ms
                print(io, "\n      left out: ", id, "  ", sym)
            end
        end
        @info String(take!(io))
    end
    if !isempty(refused)
        io = IOBuffer()
        print(io, "wrap: $(length(refused)) Julia signature(s) bound by none of the C++ functions ",
                  "named to them — different C++ names came out as one Julia name, and a caller ",
                  "could mean either; give one a name with [wrap.rename]:")
        for (sig, ms) in refused
            print(io, "\n    ", sig)
            for (sym, id) in ms
                print(io, "\n      ", id, "  ", sym)
            end
        end
        @info String(take!(io))
    end
    return keep
end

"""
    _underscore_legacy_aliases(chunks) -> (chunks, names, pairs)

`chunks` with, after each chunk of a function `_function_name_plan` gave its
own underscores (`flush_`), one forwarding method per Julia function the chunk
defines under the name the function had before (`flush(this) = flush_(this)`,
and `f_ptr` for `f__ptr`), so code written against the old name keeps working
where it was not ambiguous. A forwarder calls the function by its new name, so
it needs no thunk, kernel or slice of its own. It is left out where:

- anything in `chunks` already defines its dispatch signature: a function whose
  own spelling is the old name (spdlog's `flush()`: the old name is its), or
  any other binding;
- a forwarder of a different C++ function defines that signature too: both are
  left out and a `wrap:` line names them, never a pick between the two.

A chunk is forwarded whole or not at all, as the dedup keeps or drops a chunk
whole. `names` are the old names bound, to export; `pairs` are `old => new`,
for the dispatch table (`_dispatch_facts`' `forwards`). Not for an internal `_rb_`
name or one `[wrap.rename]` chose: `_note_legacy_name!` records neither.
"""
function _underscore_legacy_aliases(chunks::Vector{String})
    plan = _NAME_PLAN[]
    (plan === nothing || isempty(plan.legacy)) && return (chunks, String[], Pair{String,String}[])
    taken = Set{String}(k for c in chunks for k in _method_sig_keys(c))
    # chunk index => (forwarder text, its keys, C++ name, old => new)
    cands = Dict{Int,Tuple{String,Vector{String},String,Pair{String,String}}}()
    for (i, c) in enumerate(chunks)
        sym = _chunk_mangled_symbol(c)
        haskey(plan.legacy, sym) || continue
        (new, old) = plan.legacy[sym]
        fw = _legacy_forwarders(c, new, old)
        fw === nothing && continue
        ks = _method_sig_keys(fw)
        (isempty(ks) || any(k -> k in taken, ks)) && continue
        cands[i] = (fw, ks, get(plan.identity, sym, sym), old => new)
    end
    isempty(cands) && return (chunks, String[], Pair{String,String}[])
    # A signature two different C++ functions' forwarders define is neither's.
    ids = Dict{String,Set{String}}()
    for (_, (_, ks, id, _)) in cands, k in ks
        push!(get!(() -> Set{String}(), ids, k), id)
    end
    shared = sort!([k for (k, s) in ids if length(s) > 1])
    if !isempty(shared)
        io = IOBuffer()
        print(io, "wrap: $(length(shared)) earlier name(s) bound by none of the functions that had them — ",
                  "two C++ functions would take the same old name and signature; call them by their own names:")
        for k in shared
            print(io, "\n    ", k, " — ", join(sort!(collect(ids[k])), ", "))
        end
        @info String(take!(io))
        filter!(((_, v),) -> !any(k -> k in shared, v[2]), cands)
    end
    out = String[]
    names = String[]
    pairs = Pair{String,String}[]
    seen = Set{String}()
    for (i, c) in enumerate(chunks)
        push!(out, c)
        haskey(cands, i) || continue
        (fw, ks, _, pair) = cands[i]
        # Overloads of one C++ function the dedup merges: one forwarder does
        # for them all, since it calls the new name, which dispatches.
        any(k -> k in seen, ks) && continue
        union!(seen, ks)
        push!(out, fw)
        for (d, _, _) in _defined_bindings(fw)
            d in names || push!(names, d)
        end
        pair in pairs || push!(pairs, pair)
    end
    return (out, names, pairs)
end

# The forwarding methods for one chunk, or `nothing` when a definition of it
# cannot be read well enough to forward (then none is written).
function _legacy_forwarders(chunk::AbstractString, new::String, old::String)::Union{Nothing,String}
    io = IOBuffer()
    documented = occursin("\"\"\"", chunk)
    done = Set{String}()
    for line in eachsplit(String(chunk), '\n')
        m = match(r"^function\s+([A-Za-z_][A-Za-z0-9_!]*)\(", line)
        m === nothing && continue
        d = String(m.captures[1])
        o = d == new ? old :
            startswith(d, new * "_") ? old * d[ncodeunits(new)+1:end] : nothing
        o === nothing && continue
        args = _paren_contents(line, ncodeunits(m.match))
        args === nothing && return nothing
        (pos, kw) = let parts = split(args, ';'; limit = 2)
            (strip(parts[1]), length(parts) == 2 ? strip(parts[2]) : "")
        end
        call = String[]
        if !isempty(pos)
            for a in _split_toplevel_commas(pos)
                nm = strip(first(split(first(split(a, '='; limit = 2)), "::"; limit = 2)))
                splat = endswith(nm, "...")
                nm = splat ? nm[1:end-3] : nm
                Base.isidentifier(nm) || return nothing
                push!(call, splat ? "$(nm)..." : nm)
            end
        end
        kwcall = String[]
        if !isempty(kw)
            for a in _split_toplevel_commas(kw)
                nm = strip(first(split(first(split(a, '='; limit = 2)), "::"; limit = 2)))
                Base.isidentifier(nm) || return nothing
                push!(kwcall, "$(nm) = $(nm)")
            end
        end
        sig = "$o($args)"
        sig in done && continue
        push!(done, sig)
        if documented
            print(io, "\"\"\"\n    ", sig, "\n\nThe earlier name of `", d,
                  "`, kept so that code written against it still runs.\n\"\"\"\n")
        end
        print(io, "function ", sig, "\n    return ", d, "(", join(call, ", "),
              isempty(kwcall) ? "" : "; " * join(kwcall, ", "), ")\nend\n\n")
    end
    s = String(take!(io))
    return isempty(s) ? nothing : s
end

# The text between the `(` that ends at byte `start` of `line` and its
# matching `)`, or `nothing`.
function _paren_contents(line::AbstractString, start::Int)::Union{Nothing,String}
    depth = 1
    i = nextind(line, start)
    first_i = i
    while i <= ncodeunits(line)
        c = line[i]
        if c in ('(', '{', '[')
            depth += 1
        elseif c in (')', '}', ']')
            depth -= 1
            depth == 0 && return String(SubString(line, first_i, prevind(line, i)))
        end
        i = nextind(line, i)
    end
    return nothing
end

# A chunk whose function body only raises one of the generators' refusal
# errors: GeneratorC's "ABI Safety Trap" / "FFI Safety Trap" stubs and
# GeneratorCpp's untypable by-value record trap.
_is_trap_chunk(chunk::AbstractString) =
    occursin(r"Base\.error\(\"(?:\"\"\s*)?(?:ABI|FFI) Safety Trap", chunk)

# The mangled symbol a chunk was generated from, as recorded in its own
# docstring ("- Mangled symbol: `_ZN…`"). Read back off the emitted text rather
# than threaded through, for the same reason the export lists and layout tables
# are: the text is what ships, so it cannot disagree with itself.
function _chunk_mangled_symbol(chunk::AbstractString)
    m = match(r"Mangled symbol: `([^`]+)`", chunk)
    m !== nothing && return String(m.captures[1])
    # Varargs chunks document the demangled prototype instead, so fall back to
    # the symbol their own @ccall names — which is the thing that would go
    # unreachable, and the whole reason to print a symbol at all.
    m = match(r"LIBRARY_PATH\.var\"([^\"]+)\"", chunk)
    m !== nothing && return String(m.captures[1])
    m = match(r"ccall\(\(:([A-Za-z_][A-Za-z0-9_]*),\s*LIBRARY_PATH\)", chunk)
    m !== nothing && return String(m.captures[1])
    return "<unknown symbol>"
end
