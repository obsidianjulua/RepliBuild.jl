# Compiler/StlMethods.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# The STL method table: `extract_stl_method_symbols` and the readers behind it.

# =============================================================================
# STL METHOD SYMBOL EXTRACTION
# =============================================================================

"""
Normalize an STL container type by stripping default allocator arguments.
E.g., "std::vector<int, std::allocator<int> >" -> "std::vector<int>"
Handles extra spaces that nm -C outputs (e.g., "allocator<int> >").
Also strips the standard library's INLINE NAMESPACE (`__cxx11`, `__1`).
"""
function _normalize_stl_type(demangled_type::String)::String
    t = strip(demangled_type)

    # Strip the standard library's ABI inline namespace.
    #
    # Which one appears is a property of the standard library, not the platform:
    # libstdc++ puts its C++11-ABI types in `std::__cxx11::`, and libc++ puts
    # EVERYTHING in `std::__1::`. A user writes `std::vector<int>` in
    # `[types] templates`, so whichever the toolchain emits has to be folded
    # back to that spelling or the requested instantiation matches nothing.
    #
    # Only `__cxx11` was handled, which was enough for as long as the only
    # toolchain in use was libstdc++. MSYS2 CLANG64 — the environment this
    # Windows port targets, and the only MSYS2 repo shipping MLIR — is a libc++
    # toolchain, so every STL type arrived as `std::__1::vector<int,
    # std::__1::allocator<int>>`, matched no template, and the wrapper silently
    # emitted none of the `create_*` factories. Nothing errored; the functions
    # simply were not there.
    #
    # Applied to the WHOLE string, not just a prefix: the allocator arguments
    # carry the namespace too, and the allocator-stripping patterns below match
    # on `std::allocator<...>` spelled plainly.
    t = replace(t, "std::__cxx11::" => "std::", "std::__1::" => "std::")

    # Normalize spaces around angle brackets for consistent matching
    # nm -C outputs "allocator<int> >" with space before final >
    # Collapse "  >" to ">"
    while contains(t, " >")
        t = replace(t, " >" => ">")
    end

    # std::vector<T, std::allocator<T>> -> std::vector<T>. The arguments are
    # split at depth 0, and the element is normalised in turn: a
    # `std::vector<std::vector<Point<long>, std::allocator<…>>, std::allocator<…>>`
    # (clipper2's `Paths64`) has an allocator at both depths, and a greedy
    # regex took the inner one as part of the element (2026-11-13).
    if startswith(t, "std::vector<") && endswith(t, ">")
        args = _split_template_args_toplevel(t[length("std::vector<")+1:prevind(t, lastindex(t))])
        if !isempty(args)
            elem = _normalize_stl_type(String(rstrip(args[1], [',', ' '])))
            return "std::vector<$elem>"
        end
    end

    # std::basic_string<char, std::char_traits<char>, std::allocator<char>>
    #
    # Anchored on the closing `>`, and that anchor is the whole point. Written as
    # a bare `startswith`, this branch also swallowed basic_string's NESTED
    # helper classes — libc++ has several — so
    #
    #   std::basic_string<char, ...>::__annotation_guard
    #
    # normalized to `std::basic_string<char>` and its members were recorded as
    # the string's own. Dedup keeps the FIRST match per method name, so
    # `~__annotation_guard()` was stored as the string's destructor and the real
    # `~basic_string()` never got in. CppString then destroyed itself by calling
    # a guard's destructor on a string: EXCEPTION_ACCESS_VIOLATION inside
    # __is_long, one frame under ~__annotation_guard.
    #
    # The vector/map/unordered_map branches below are `$`-anchored regexes and
    # were never exposed to this. libstdc++ does not emit these helpers, so the
    # defect was latent on Linux and immediate on libc++.
    if startswith(t, "std::basic_string<char") && endswith(t, ">")
        return "std::basic_string<char>"
    end

    # std::map<K, V, std::less<K>, std::allocator<...>> -> std::map<K, V>, and
    # std::unordered_map<K, V, std::hash<K>, std::equal_to<K>, std::allocator<...>>
    # -> std::unordered_map<K, V>: the first two depth-0 arguments, each
    # normalised in turn.
    for head in ("std::map<", "std::unordered_map<")
        if startswith(t, head) && endswith(t, ">")
            args = _split_template_args_toplevel(t[length(head)+1:prevind(t, lastindex(t))])
            if length(args) >= 2
                k = _normalize_stl_type(String(strip(args[1])))
                v = _normalize_stl_type(String(strip(args[2])))
                return head * k * ", " * v * ">"
            end
        end
    end

    return t
end

"The comma-separated arguments of a template argument list, split at angle-bracket and parenthesis depth 0."
function _split_template_args_toplevel(s::AbstractString)::Vector{String}
    out = String[]
    depth = 0
    start = firstindex(s)
    i = start
    while i <= lastindex(s)
        c = s[i]
        if c == '<' || c == '('
            depth += 1
        elseif c == '>' || c == ')'
            depth -= 1
        elseif c == ',' && depth == 0
            push!(out, String(strip(s[start:prevind(s, i)])))
            start = nextind(s, i)
        end
        i = nextind(s, i)
    end
    push!(out, String(strip(s[start:end])))
    return out
end

"""
Classify an STL method from its demangled name.
Returns (method_name, is_const) or nothing if not a recognized method.
"""
function _classify_stl_method(method_sig::String, container_type::String="")::Union{Tuple{String,Bool}, Nothing}
    sig = strip(method_sig)
    is_map = startswith(container_type, "std::map") || startswith(container_type, "std::unordered_map")

    # An ABI tag is not part of the method's identity, so it is dropped before
    # any of the name tests below.
    #
    # libc++ marks nearly every inline member `_LIBCPP_HIDE_FROM_ABI`, which
    # expands to an `abi_tag` attribute, and the tag mangles into the symbol
    # AFTER the name: `_ZNKSt3__16vectorIiNS_9allocatorIiEEE4sizeB9nqe220108Ev`,
    # demangling to `size[abi:nqe220108]() const`. Every test here is a
    # `startswith(sig, "size(")`, so every tagged member failed to classify and
    # was dropped — std::vector<int> came out of a real build with exactly ONE
    # method (the destructor, which survived only because its test is on the
    # leading `~`, and the tag trails the name). CppVector then had no size and
    # no push_back thunk to call.
    #
    # libstdc++ tags only `std::__cxx11` string/list members, so on Linux this
    # cost a couple of methods and was never traced; on libc++ it costs the
    # whole container. Same treatment as Wrapper/Cpp/IdentifiersCpp.jl, which
    # strips these tags for the same reason.
    sig = replace(sig, r"\[abi:[^\]]*\]" => "")

    # Default constructor only: ClassName(). Allocator/copy/size overloads
    # (`vector(allocator const&)`, `map(less const&, allocator const&)`) are
    # real symbols and used to classify as constructor too — but the Julia
    # factory calls T() with no extra args, so binding any of those is a
    # one-argument invoke of a two-argument callee. Empty parens only.
    if occursin(r"^(vector|basic_string|map|unordered_map|set|deque|list)\(\s*\)", sig)
        return ("constructor", false)
    end

    # Destructor: ~ClassName()
    if startswith(sig, "~")
        return ("destructor", false)
    end

    # Known methods
    is_const = endswith(sig, " const") || endswith(sig, ") const")

    if startswith(sig, "size(")
        return ("size", true)
    elseif startswith(sig, "data(")
        return ("data", is_const)
    elseif startswith(sig, "push_back(")
        return ("push_back", false)
    elseif startswith(sig, "operator[](")
        # Map operator[] takes key by const ref (ptr), vector takes size_t (i64)
        return (is_map ? "map_subscript" : "subscript", is_const)
    elseif startswith(sig, "clear(")
        return ("clear", false)
    elseif startswith(sig, "reserve(")
        return ("reserve", false)
    elseif startswith(sig, "resize(")
        return ("resize", false)
    elseif startswith(sig, "empty(")
        return ("empty", true)
    elseif startswith(sig, "begin(")
        # unordered_map::begin(size_type) is the bucket API, not iterator begin().
        occursin(r"^begin\(\s*\)", replace(sig, r"\s+const$" => "")) || return nothing
        return ("begin", is_const)
    elseif startswith(sig, "end(")
        occursin(r"^end\(\s*\)", replace(sig, r"\s+const$" => "")) || return nothing
        return ("end_", is_const)
    elseif startswith(sig, "c_str(")
        return ("c_str", true)
    elseif startswith(sig, "length(")
        return ("length", true)
    elseif startswith(sig, "append(")
        return ("append", false)
    elseif startswith(sig, "capacity(")
        return ("capacity", true)
    elseif startswith(sig, "back(")
        return ("back", is_const)
    elseif startswith(sig, "front(")
        return ("front", is_const)
    elseif startswith(sig, "pop_back(")
        return ("pop_back", false)
    elseif startswith(sig, "erase(")
        # Iterator overloads take a tree/node iterator, not a key. CppMap.delete!
        # passes a pointer to K. Binding erase(iterator) is a heap smash
        # (_Rb_tree_rebalance_for_erase). The paren-aware split made these
        # visible; they used to be dropped because `std::_Rb_tree_iterator`
        # stole the class/method `::`.
        #
        # BOTH standard libraries' spellings, or the guard is Linux-only:
        # libstdc++ writes `__normal_iterator` / `_Rb_tree_iterator`, libc++
        # writes vector's as `__wrap_iter` — no "iterator" anywhere in it. map
        # is caught either way (libc++'s is `__map_iterator`), so only vector
        # diverged, and only into a thunk nothing currently calls; match both
        # so the two hosts bind the same set rather than resting on that.
        (occursin(r"iterator"i, sig) || occursin("__wrap_iter", sig)) && return nothing
        return ("erase", false)
    elseif startswith(sig, "insert(")
        # Same two spellings as erase above — libc++'s vector iterator is
        # `__wrap_iter`, which `r"iterator"i` does not see.
        (occursin(r"iterator"i, sig) || occursin("__wrap_iter", sig)) && return nothing
        return ("insert", false)
    elseif startswith(sig, "find(")
        return ("find", is_const)
    elseif startswith(sig, "count(")
        return ("count", true)
    elseif startswith(sig, "at(")
        # Map at() takes key by const ref (ptr), vector takes size_t (i64)
        return (is_map ? "map_at" : "at", is_const)
    end

    return nothing
end

"""
    _stl_split_class_method(demangled) -> (class, method_sig) or nothing

Split a demangled `Class::method(args)` on the last `::` that is still the
class/method boundary: angle-bracket depth 0 AND parenthesis depth 0.

A scan that only tracks `<>` takes the last `::` in the whole string, so
constructor arguments like `std::allocator<int>` steal the split:

    std::vector<int, std::allocator<int> >::vector(std::allocator<int> const&)
                                            last :: was here ↑ inside the args
    class  = "std::vector<…>::vector(std"
    method = "allocator<int> const&)"     # dropped: not in the template set

`size()` and `push_back(int&&)` have no `::` in the args, so they happened
to work. Empty-paren `vector()` also worked — which is why the default ctor
was the only constructor extract ever stored, when it was in the .so at all.
"""
function _stl_split_class_method(demangled::AbstractString)::Union{Tuple{String,String}, Nothing}
    angle = 0
    paren = 0
    last_sep = -1
    for i in eachindex(demangled)
        c = demangled[i]
        if c == '<'
            angle += 1
        elseif c == '>'
            angle -= 1
        elseif c == '('
            paren += 1
        elseif c == ')'
            paren -= 1
        elseif angle == 0 && paren == 0 && c == ':' &&
               i < lastindex(demangled) && demangled[nextind(demangled, i)] == ':'
            last_sep = i
        end
    end
    last_sep > 0 || return nothing
    # last_sep is the first ':' of `::`. Class ends the character before;
    # method_sig starts after both colons. Demangled names are ASCII.
    return (String(demangled[1:last_sep-1]), String(demangled[last_sep+2:end]))
end

"""
Extract STL method symbols from the compiled binary.
Uses nm to find mangled names of template-instantiated STL methods, keeping only
the ones the loader can bind (see `_stl_methods_from_nm`).
Returns Dict mapping normalized container type -> vector of method info dicts.
`table` is the TOML table the entries are in, for the messages (`_types_table`).
"""
function extract_stl_method_symbols(binary_path::String, templates::Vector{String};
                                    table::AbstractString = "[types]")::Dict{String,Any}
    if isempty(templates)
        return Dict{String,Any}()
    end

    # Every global symbol, defined (T/W: the library's own, template
    # instantiations among them) AND undefined (U: what the library calls in
    # the C++ runtime), in the symbol table's own order (`-p`) so the two
    # listings pair line by line (`_stl_methods_from_nm`).
    (mangled_output, exitcode1) = BuildBridge.execute("nm", ["-gp", binary_path])
    if exitcode1 != 0
        @warn "nm failed for STL symbol extraction"
        return Dict{String,Any}()
    end

    (demangled_output, exitcode2) = BuildBridge.execute("nm", ["-gpC", binary_path])
    if exitcode2 != 0
        @warn "nm demangled failed for STL symbol extraction"
        return Dict{String,Any}()
    end

    # An undefined member of a listed container is bindable when the library's
    # OWN handle resolves it: glibc's dlsym searches a library's dependency
    # tree, so libstdc++'s `basic_string<char>` members answer through the
    # library that links them. A PE handle resolves only the DLL's own exports,
    # so there the probe resolves none and nothing changes.
    undefined = Set{String}(_nm_undefined_names(mangled_output))
    resolvable = isempty(undefined) ? Set{String}() : _resolved_through_library(binary_path, undefined)

    (stl_methods, unbindable) = _stl_methods_from_nm(mangled_output, demangled_output, templates;
                                                     runtime = _runtime_symbol_names(binary_path),
                                                     resolvable = resolvable)
    runtime_n = sum(count(m -> get(m, "runtime_library", false) == true, ms) for ms in values(stl_methods); init = 0)
    runtime_n == 0 || println("  STL: $runtime_n member(s) of $table templates bind from the C++ runtime " *
                              "library through the library's own handle")
    if !isempty(unbindable)
        shown = join(first(unbindable, 8), "\n  ")
        more = length(unbindable) > 8 ? "\n  … and $(length(unbindable) - 8) more" : ""
        @warn "STL: $(length(unbindable)) member(s) of $table templates are in the symbol " *
              "table but neither among the library's runtime symbols nor resolvable through " *
              "its handle, so no thunk can bind them; the wrapper leaves them out:\n  $shown$more"
    end
    # An entry with no table is never silent: clipper2's
    # `std::vector<Clipper2Lib::Point64>` and fmt's `fmt::basic_memory_buffer<char>`
    # both produced none, and nothing said so (2026-11-13).
    for (entry, why) in _stl_table_gaps(templates, stl_methods)
        @warn "STL: $table templates entry $(repr(entry)) yields no container table: $(replace(why, "[types]" => table))"
    end
    return stl_methods
end

"The STL containers the method table and the wrapper's factories know."
const _STL_TABLE_CONTAINERS = ("std::vector<", "std::basic_string<", "std::map<", "std::unordered_map<")

"Whether a `[types] templates` entry, as written, names a container of `_STL_TABLE_CONTAINERS`."
_is_stl_table_entry(t::AbstractString) =
    t == "std::string" || any(p -> startswith(t, p), _STL_TABLE_CONTAINERS)

"""
    _stl_table_gaps(templates, stl_methods) -> Vector{Tuple{String,String}}

Each `[types] templates` entry with no method table, with why. A template
outside `_STL_TABLE_CONTAINERS` (`fmt::basic_memory_buffer<char>`) is
instantiated for its DWARF alone and gets no factory, which `[types]
templates` is also for; one of the known containers with no table had no
member in the symbol table under the compiler's spelling of it.
"""
function _stl_table_gaps(templates, stl_methods)::Vector{Tuple{String,String}}
    gaps = Tuple{String,String}[]
    for t in templates
        key = t == "std::string" ? "std::basic_string<char>" : String(t)
        (haskey(stl_methods, key) && !isempty(stl_methods[key])) && continue
        haskey(stl_methods, String(t)) && !isempty(stl_methods[String(t)]) && continue
        if any(p -> startswith(key, p), _STL_TABLE_CONTAINERS)
            push!(gaps, (String(t), "no member of it is in the library's symbol table under the compiler's " *
                                    "spelling (the instantiation TU tags each entry; is the type complete " *
                                    "where the TU includes it?)"))
        else
            push!(gaps, (String(t), "it is not a container the STL table knows (std::vector, std::string, " *
                                    "std::map, std::unordered_map); it was instantiated so its DWARF exists, " *
                                    "which is all [types] templates does for it, and no factory is emitted"))
        end
    end
    return gaps
end

"""
    _stl_template_tags(demangled_output) -> Dict{Int,String}

Entry index → the compiler's canonical spelling of the listed type, read off
the `replibuild_force::tag<T, N>(T*)` instantiations the templates TU emits
(`_write_template_tu`), each normalised as the method table normalises nm's
container spellings. A listed `std::vector<Clipper2Lib::Point64>` is spelled
`std::vector<Clipper2Lib::Point<long>, std::allocator<…>>` on every member
symbol, which no string match on the recipe's typedef could find.
"""
function _stl_template_tags(demangled_output::AbstractString)::Dict{Int,String}
    tags = Dict{Int,String}()
    marker = "replibuild_force::tag<"
    for line in eachsplit(demangled_output, '\n')
        i = findfirst(marker, line)
        i === nothing && continue
        start = last(i) + 1
        depth = 1
        j = start
        stop = 0
        while j <= lastindex(line)
            c = line[j]
            if c == '<'
                depth += 1
            elseif c == '>'
                depth -= 1
                depth == 0 && (stop = j; break)
            end
            j = nextind(line, j)
        end
        stop == 0 && continue
        inner = String(line[start:prevind(line, stop)])
        k = findlast(',', inner)
        k === nothing && continue
        n = tryparse(Int, strip(inner[nextind(inner, k):end]))
        n === nothing && continue
        tags[n] = _normalize_stl_type(String(strip(inner[1:prevind(inner, k)])))
    end
    return tags
end

"""
    _nm_undefined_names(nm_output) -> Vector{String}

The names of the undefined (`U`) symbols in an `nm -g` listing, their version
suffix cut (`_ZNSt…@GLIBCXX_3.4.21` is how nm spells a reference to a versioned
symbol; `dlsym` takes the bare name).
"""
function _nm_undefined_names(nm_output::AbstractString)::Vector{String}
    return [name for (typ, _, name) in _nm_symbol_lines(nm_output) if typ == "U"]
end

"""
    _nm_symbol_lines(nm_output) -> Vector{NTuple{3,String}}

Every code or undefined symbol of an `nm -g` listing as `(type, address,
name)`: a defined code symbol (`T`/`W`/`t`/`w`, after a hex address) with its
address, an undefined one (`U`, no address) with `""`. The name is everything
after the type, so a demangled name keeps its spaces, and an undefined name
loses its version suffix (`@GLIBCXX_3.4.21`; demangled lines carry it too).
Lines of other kinds (data, weak undefined `w` without an address) are left out
of both listings alike, so the two pair by position.
"""
function _nm_symbol_lines(nm_output::AbstractString)::Vector{NTuple{3,String}}
    out = NTuple{3,String}[]
    for line in eachsplit(nm_output, '\n')
        parts = split(strip(line))
        length(parts) >= 2 || continue
        if parts[1] == "U"
            name = join(parts[2:end], " ")
            push!(out, ("U", "", String(replace(name, r"@[A-Za-z0-9_.]+$" => ""))))
        elseif length(parts) >= 3 && String(parts[2]) in ("T", "W", "t", "w") &&
               occursin(r"^[0-9a-fA-F]+$", parts[1])
            push!(out, (String(parts[2]), String(parts[1]), join(parts[3:end], " ")))
        end
    end
    return out
end

"""
    _resolved_through_library(lib_path, names) -> Set{String}

The `names` that `dlsym` resolves through `lib_path`'s OWN handle, never
`RTLD_DEFAULT`, whose answer could be another copy of the runtime (Julia's
own libstdc++: the zlib lesson). Read from symbol tables
(`_reached_through_handle`): the build does not load the library it built. An
empty set when the tables cannot be read; the caller then has today's table.
"""
function _resolved_through_library(lib_path::AbstractString, names)::Set{String}
    found = _reached_through_handle(lib_path, names)
    if found === nothing
        @warn "STL: could not read $(basename(lib_path))'s dynamic table to probe its runtime symbols"
        return Set{String}()
    end
    return found
end

"""
    _stl_methods_from_nm(mangled_output, demangled_output, templates; runtime=nothing)
        -> (stl_methods, unbindable)

The STL method table, read from `nm -g --defined-only` output (mangled and `-C`).

`runtime` is `_runtime_symbol_names` of the same binary. A symbol outside it is
skipped: its thunk would call a name the loader cannot bind, and one such thunk
fails the library's whole JIT module, so every Tier-2 function of the library
goes down with it. That is what libc++ 23 did on Windows — its members were
`T` in nm and absent from the export directory. `nothing` keeps nm's answer.

`unbindable` names each `Container::method` that had symbols but no bindable
variant, for the caller to report. A method whose other variant binds (a C1
constructor beside an exported C2) is not unbindable.

`resolvable` is the set of UNDEFINED symbols (`U` lines, version suffix cut)
the library's own handle resolves (`_resolved_through_library`): a member of a
listed container the library calls in the C++ runtime rather than
instantiating itself. Such a member enters the table marked
`"runtime_library" => true`, and the JIT binds it at the address the handle
gives (`JITManager`); an undefined member outside `resolvable` is unbindable.
Undefined lines have no address, so they pair with their mangled names by
position, which needs both listings in the symbol table's own order
(`nm -gp`, `nm -gpC`); listings that do not line up (the address-keyed shape
the older callers and tests pass) keep the address map and see no undefined
symbol (2026-11-13).
"""
function _stl_methods_from_nm(mangled_output::AbstractString, demangled_output::AbstractString,
                              templates::Vector{String};
                              runtime::Union{Nothing,AbstractSet{<:AbstractString}}=nothing,
                              resolvable::Union{Nothing,AbstractSet{<:AbstractString}}=nothing)
    # Build address -> mangled mapping (include T and W symbol types)
    address_to_mangled = Dict{String,String}()
    address_to_type = Dict{String,String}()
    for line in split(mangled_output, '\n')
        line = strip(line)
        isempty(line) && continue
        parts = split(line)
        if length(parts) >= 3 && parts[2] in ("T", "W", "t", "w")
            address_to_mangled[parts[1]] = parts[3]
            address_to_type[parts[1]] = parts[2]
        end
    end

    # Every code (T/W/t/w, with an address) or undefined (U, no address) line
    # of a listing as `(type, address, name)`, the version suffix cut from an
    # undefined name. The two listings pair by position when they line up
    # (same count, same type at each line: `nm -gp` and `nm -gpC`); only then
    # is an undefined symbol reachable, since it has no address to pair by.
    m_syms = _nm_symbol_lines(mangled_output)
    d_syms = _nm_symbol_lines(demangled_output)
    positional = length(m_syms) == length(d_syms) &&
                 all(i -> m_syms[i][1] == d_syms[i][1], eachindex(m_syms))

    # Build normalized template set for matching. Only a container the table
    # knows (`_STL_TABLE_CONTAINERS`) gets a table: any other entry is
    # instantiated for its DWARF alone. A library class template listed here
    # (concurrencpp's `lazy_result<bool>`) got one, whose destructor or
    # `count()` the STL thunk pass then thunked a second time beside the
    # function-thunk pass, and the redefinition failed the library's whole
    # thunk module (2026-12-11). As the tagged path below already did.
    template_set = Set{String}()
    for t in templates
        _is_stl_table_entry(t) || continue
        push!(template_set, t)
        # Also add common aliases
        if t == "std::string"
            push!(template_set, "std::basic_string<char>")
        elseif t == "std::basic_string<char>"
            push!(template_set, "std::string")
        end
    end
    # The compiler's spelling of each entry (`_stl_template_tags`), so a member
    # spelled `std::vector<Clipper2Lib::Point<long>>` matches the entry written
    # `std::vector<Clipper2Lib::Point64>`. The table is keyed by the entry as
    # written, which names the factory; each member records the canonical
    # spelling (`container`), which the generator reads for the element type.
    canonical_to_entry = Dict{String,String}()
    for (n, canon) in _stl_template_tags(demangled_output)
        1 <= n + 1 <= length(templates) || continue
        # Only a container the table knows: a tagged `fmt::basic_memory_buffer`
        # has `size()` and `data()` too, and would otherwise get a table no
        # factory reads and thunks nothing calls, instead of the warning that
        # says what [types] templates does for it.
        any(p -> startswith(canon, p), _STL_TABLE_CONTAINERS) || continue
        entry = String(templates[n + 1])
        entry == "std::string" && (entry = "std::basic_string<char>")
        canon == entry && continue
        canonical_to_entry[canon] = entry
    end

    # Debug: print what we're looking for
    @debug "STL template set: $template_set"

    stl_methods = Dict{String,Any}()
    skipped = Set{Tuple{String,String}}()   # (container, method) with an unbindable symbol

    for (i, (sym_type, address, demangled)) in enumerate(d_syms)
        is_undefined = sym_type == "U"
        # An undefined symbol is a candidate only when it can be paired and
        # the handle resolves it.
        is_undefined && !(positional && resolvable !== nothing) && continue

        # Match pattern: ContainerType::MethodSignature. Paren-aware: see
        # `_stl_split_class_method` — a `<>`-only scan walks into ctor args.
        class_method = _stl_split_class_method(demangled)
        class_method === nothing && continue
        container_full, method_sig = class_method

        # Normalize the container type
        container_normalized = _normalize_stl_type(container_full)

        # Check if this container matches any configured template, as written
        # or in the compiler's spelling of it.
        canonical = container_normalized
        if haskey(canonical_to_entry, container_normalized)
            container_normalized = canonical_to_entry[container_normalized]
        elseif !(container_normalized in template_set)
            continue
        end

        # Classify the method
        classification = _classify_stl_method(method_sig, container_normalized)
        isnothing(classification) && continue

        (method_name, is_const) = classification

        # Get mangled name: its own line's when the listings line up, else
        # the one at its address.
        mangled = positional ? m_syms[i][3] : get(address_to_mangled, address, "")
        isempty(mangled) && continue

        # For constructors/destructors, accept C1/C2 and D1/D2 variants
        # (no filtering — we'll deduplicate later by keeping the first match per method)
        if method_name == "destructor"
            # Skip D0 (deleting destructor) — it calls operator delete which we don't want
            if occursin("D0", mangled)
                continue
            end
        end

        # Before the dedup below, so an unbindable variant cannot shadow a
        # bindable one (C1 first in nm, only C2 exported). A defined symbol
        # must be among the library's runtime symbols; an undefined one must
        # resolve through its handle.
        if is_undefined
            if !(mangled in resolvable)
                push!(skipped, (container_normalized, method_name))
                continue
            end
        elseif runtime !== nothing && !(mangled in runtime)
            push!(skipped, (container_normalized, method_name))
            continue
        end

        # Store (deduplicate: keep first match per method name per container)
        if !haskey(stl_methods, container_normalized)
            stl_methods[container_normalized] = Dict{String,Any}[]
        end

        # Check if we already have this method (dedup overloads — keep first)
        existing_methods = Set(get(m, "method", "") for m in stl_methods[container_normalized])
        if method_name in existing_methods
            continue
        end

        entry = Dict{String,Any}(
            "mangled" => mangled,
            "demangled" => demangled,
            "method" => method_name,
            "is_const" => is_const,
            "full_signature" => method_sig
        )
        canonical == container_normalized || (entry["container"] = canonical)
        # Lives in the C++ runtime library, not in this one: the JIT binds it
        # at the address the library's handle resolves (`JITManager`).
        is_undefined && (entry["runtime_library"] = true)
        push!(stl_methods[container_normalized], entry)
    end

    kept(c, m) = any(x -> get(x, "method", "") == m, get(stl_methods, c, Dict{String,Any}[]))
    unbindable = sort!([string(c, "::", m) for (c, m) in skipped if !kept(c, m)])
    return (stl_methods, unbindable)
end
