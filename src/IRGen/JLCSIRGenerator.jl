#!/usr/bin/env julia
# JLCSIRGenerator.jl - Generate MLIR JLCS dialect IR from DWARF vtable data
# The bridge between binary analysis and executable IR

module JLCSIRGenerator

using ..DWARFParser
import ..MLIRNative: CXX_PERSONALITY
import ..host_record_abi
import .._read_json
import .._scope_suffixes, .._outside_template_args
import ..Compiler
import JSON

# Modular includes
include("ir_gen/TypeUtils.jl")
include("ir_gen/StructGen.jl")
include("ir_gen/FunctionGen.jl")
include("ir_gen/STLContainerGen.jl")
include("ir_gen/ArrayViewGen.jl")

using .TypeUtils
using .StructGen
using .FunctionGen
using .STLContainerGen
using .ArrayViewGen

export generate_jlcs_ir, generate_mlir_module

"""
    EH_RUNTIME_SYMBOLS

C++ exception-runtime symbols the module prologue declares itself, and which
must therefore never also be given a function thunk.

The prologue emits `llvm.func @<name>` for each of these. If the same name
reaches the function-thunk pass it emits `func.func private @<name>` for it too,
and MLIR rejects the whole module: *redefinition of symbol named …*. Not a
partial failure — nothing lowers.

This is invisible on Linux, where the C++ runtime is a shared libstdc++ and none
of these appear in the wrapped library's own DWARF. mingw-w64 links its runtime
pieces STATICALLY into the DLL, so they land in the binary's debug info and
arrive in `metadata["functions"]` looking like ordinary API — the personality
routine included. (The same statically-linked CRT is why a Windows wrapper also
sees `atexit`, `cos`, `sqrt` and friends among its "functions".)

Both personality spellings are listed, not just this host's: the metadata is
read from a binary, and a binary built by a different toolchain than the one
running is exactly the ingest case.
"""
const EH_RUNTIME_SYMBOLS = Set([
    "__gxx_personality_v0", "__gxx_personality_seh0",
    "__cxa_begin_catch", "__cxa_end_catch",
    "jlcs_set_pending_exception", "jlcs_catch_current_exception",
])

"""
    _collect_class_raii(metadata) -> Dict{String,Dict{Symbol,String}}

Resolve per-class RAII symbols from DWARF metadata: the destructor that ends
an object where it stands (`_choose_destructor!`: the complete-object `D1`,
else the base-object `D2` where it takes no VTT) and, when present, the copy
constructor (`C1` preferred, signature `(const T&)`) and the move constructor
(`:move_ctor`, signature `(T&&)`). The deleting destructor (`D0`) also frees
the object: it is `:dtor` only for a class the library gives nothing else,
and `:no_dtor` then says why no temporary of the class can be ended.

Symbol presence is the gate (the repo's symbol-presence law): a truly trivial
destructor is never emitted as a symbol, so a class appearing here is
non-trivial for the purposes of calls under the Itanium ABI — by-value
crossings must go through a caller-owned temporary that is destructed after
the call, which is exactly what the scope-RAII producer emits.

An entry is keyed by the class's key in `struct_definitions` (`NRes` for
`ns::NRes`), which is how a parameter and every other table name it, and by
the class as the demangler spells it only when it has no entry there. Keyed
by that spelling alone, a class in a namespace was never found for a
parameter. `:class` keeps the spelling; two classes on one key are
`:ambiguous`. Each entry also says how a by-value parameter's temporary is
made (`:temp`, with `:ctor` or `:why`: `FunctionGen.value_temporary`; or
`"caller"` where the wrapper makes it with the build's own functions,
`_caller_temporary`), and
`:symbols` lists every constructor and destructor it was chosen from, for the
JIT's pre-flight (`lifetime_callees`).
"""
# The demangled form of a constructor is `<fully-qualified class>::<bare name>(`
# — `pugi::xml_node::xml_node(…)`, not `pugi::xml_node::pugi::xml_node(…)`.
# Interpolating the class twice built the latter, which matches no real demangle,
# so every NAMESPACED class silently recorded no copy constructor and the
# scope-RAII producer never emitted one for it. Non-namespaced fixture classes
# were unaffected, which is why nothing caught it.
#
# Bare name = the last `::` segment of the class with template arguments removed
# FIRST, since those can themselves contain `::` (`Foo<std::string>`). Wrapper's
# `_bare_type_name_cpp` does the same job; IRGen is the lower layer and cannot
# import from Wrapper, so this is a deliberate small local scan rather than a
# third copy of a shared helper.
function _bare_class_name(cls::AbstractString)::String
    cut = findfirst('<', cls)
    base = cut === nothing ? cls : cls[1:prevind(cls, cut)]
    sep = findlast("::", base)
    return sep === nothing ? String(base) : String(base[nextind(base, last(sep)):end])
end

"""
    apply_type_imports!(metadata, dir) -> metadata

The thunk side of cross-library type identity (Wrapper/TypeImports.jl). A
wrapper that imported types from earlier libraries of its graph left
`type_imports.json` beside its library: for each imported key, the owner's
`struct_definitions` entry (its `conflict` marks included), its `record_abi`
facts and its constructor and destructor rows. Merged here into the metadata
`JITManager.initialize_global_jit` and `ThunkBuilder.build_aot_thunks` hand to
`generate_jlcs_ir`: the owner's entry replaces this library's for the key and
is added where it had none, so a thunk crossing the owner's record by value,
or a record embedding it, has its layout (`by_value_crossing` says `:layout`
where it said `:opaque`), and `_collect_class_raii` finds the owner's copy
constructor and destructor. Those rows are marked `imported_raii` and get no
thunk of their own. Without the file nothing changes.
"""
function apply_type_imports!(metadata, dir::AbstractString)
    path = joinpath(dir, "type_imports.json")
    isfile(path) || return metadata
    file = _read_json(path)
    imports = get(file, "imports", Dict{String,Any}())
    isempty(imports) && return metadata
    defs = get!(metadata, "struct_definitions", Dict{String,Any}())
    abi = get!(metadata, "record_abi", Dict{String,Any}())
    funcs = get!(metadata, "functions", Any[])
    have = Set{String}(String(get(f, "mangled", "")) for f in funcs if f isa AbstractDict)
    for key in sort!(collect(keys(imports)); by = string)
        imp = imports[key]
        entry = get(imp, "owner_entry", nothing)
        entry isa AbstractDict || continue
        defs[key] = entry
        ra = get(imp, "record_abi", nothing)
        ra isa AbstractDict && !haskey(abi, key) && (abi[key] = ra)
        for row in get(imp, "raii", Any[])
            row isa AbstractDict || continue
            m = String(get(row, "mangled", ""))
            (isempty(m) || m in have) && continue
            row["imported_raii"] = true
            push!(funcs, row)
            push!(have, m)
        end
    end
    return metadata
end

_collect_class_raii(metadata; demangle = Compiler._demangle)::Dict{String,Dict{Symbol,String}} =
    TypeUtils.with_record_index(() -> _collect_class_raii_indexed(metadata, demangle),
                                get(metadata, "struct_definitions", nothing))

function _collect_class_raii_indexed(metadata, demangle)::Dict{String,Dict{Symbol,String}}
    raii = Dict{String,Dict{Symbol,String}}()
    structs = get(metadata, "struct_definitions", Dict{String,Any}())
    key_of = Dict{String,String}()      # a class as the demangler spells it → its table key
    destructors = Dict{String,Dict{Symbol,String}}()   # per key, each variant the library defines
    for f in get(metadata, "functions", [])
        get(f, "is_method", false) || continue
        # A call through the vtable ends whatever object it is given, under
        # the destructor's name (`Compiler._virtual_destructor_plan`): a
        # temporary is exactly this class, and its destructor is the symbol.
        haskey(f, "virtual_dispatch") && continue
        cls = String(get(f, "class", ""))
        isempty(cls) && continue
        mangled = String(get(f, "mangled", ""))
        isempty(mangled) && continue
        demangled = String(get(f, "demangled", ""))

        is_dtor = occursin("~", demangled)
        (is_dtor || occursin("$(cls)::$(_bare_class_name(cls))(", demangled)) || continue
        key = get!(() -> _class_table_key(cls, structs), key_of, cls)
        entry = get!(raii, key, Dict{Symbol,String}())
        owner = get!(entry, :class, cls)
        if owner != cls
            # Distinct classes sharing a bare name share the key. The first
            # keeps the entry, and no temporary is made for either.
            entry[:ambiguous] = join(sort!(unique!(push!(String.(split(get(entry, :ambiguous, owner), "; ")), cls))), "; ")
            continue
        end

        if is_dtor
            # Destructor: every variant is kept, and one is chosen below. A
            # base-object destructor with a parameter after `this` takes a VTT.
            found = get!(destructors, key, Dict{Symbol,String}())
            variant = _destructor_variant(mangled)
            get!(found, variant, mangled)
            variant === :d2 && any(p -> get(p, "name", "") != "this", get(f, "parameters", [])) &&
                (found[:d2_vtt] = mangled)
        else
            # Constructor: a copy ctor takes exactly one param of `const cls&`,
            # a move ctor one of `cls&&` (metadata params exclude the implicit
            # `this`). DWARF spells the parameter by the class's bare name.
            params = get(f, "parameters", [])
            explicit = [p for p in params if get(p, "name", "") != "this"]
            length(explicit) == 1 || continue
            pct = strip(replace(String(get(explicit[1], "c_type", "")), r"\b(?:const|volatile)\b" => ""))
            slot = endswith(pct, "&&") ? :move_ctor : endswith(pct, "&") ? :copy_ctor : nothing
            slot === nothing && continue
            base = strip(rstrip(pct, '&'))
            (base == key || base in _scope_suffixes(cls)) || continue
            if !haskey(entry, slot) || (occursin("C1E", mangled) && !occursin("C1E", entry[slot]))
                entry[slot] = mangled
                # A whole call the forced unit made for a constructor it had
                # nothing to emit for names that constructor (`:copy_ctor_of`,
                # `:move_ctor_of`), for `FunctionGen.value_temporary`.
                d = get(f, "default_arguments", nothing)
                of_slot = slot === :copy_ctor ? :copy_ctor_of : :move_ctor_of
                if d isa AbstractDict && get(d, "inlined", false) == true
                    entry[of_slot] = String(get(d, "of", ""))
                else
                    delete!(entry, of_slot)
                end
            end
        end
        entry[:symbols] = haskey(entry, :symbols) ? entry[:symbols] * " " * mangled : mangled
    end
    for (key, found) in destructors
        haskey(raii, key) && _choose_destructor!(raii[key], found, key, structs)
    end
    # Only classes with a resolvable destructor participate
    filter!(p -> haskey(p.second, :dtor), raii)

    # How each class's by-value temporary is made, decided once here so the
    # thunk generator and GeneratorCpp read one answer.
    record_abi = get(metadata, "record_abi", Dict{String,Any}())
    unemitted = _unemitted_constructors(metadata)
    own = get(metadata, "ownership", nothing)
    own_types = own isa AbstractDict ? get(own, "types", nothing) : nothing
    for key in sort!(collect(keys(raii)))
        entry = raii[key]
        # A class whose facts cannot be read is one class without a
        # temporary: this table is built on every load, and one class is not
        # worth the library's thunks.
        (how, ctor, why) = try
            FunctionGen.value_temporary(entry, key, structs, record_abi, unemitted; demangle)
        catch err
            ("none", "", "how to copy it could not be read from the metadata ($(first(sprint(showerror, err), 200)))")
        end
        # No temporary the thunk can make: where the build's compiler made
        # the functions that copy, move and end one, the WRAPPER makes it
        # (`_caller_temporary`).
        how == "none" && _caller_temporary(entry, key, structs, own_types) && ((how, ctor, why) = ("caller", "", ""))
        entry[:temp] = how
        isempty(ctor) || (entry[:ctor] = ctor)
        isempty(why) || (entry[:why] = why)
    end
    return raii
end

"""
    _caller_temporary(entry, key, structs, own_types) -> Bool

Whether the temporary of a by-value parameter of class `key`, which the thunk
cannot make (`FunctionGen.value_temporary` said `"none"`), is made by the
wrapper instead: `entry[:temp]` is then `"caller"`. The library defines no
copy or move constructor a caller may use (an implicit or inline one nothing
in it called, tinygltf's `URICallbacks`), or no destructor that ends a
temporary where it stands; but the build's ownership unit compiled the type's
own copy, move and end (`OwnershipUnit`, the metadata's `ownership.types`).
The wrapper then makes the temporary with them (`CxxObjects.byvalue`), passes
its address, and ends it after the call (`settle!`); the thunk passes that
address as it stands and makes nothing.

Only where the compiler said the type can be copied or moved, at a size and
alignment the wrapper can hold (the conditions GeneratorCpp's ownership plan
asks), and never for a key two classes share (`:ambiguous`, several
`scopes`): the facts are filed under the name, and could be the other's.
Metadata without `ownership` keeps the refusal.
"""
function _caller_temporary(entry::AbstractDict, key::AbstractString, structs, own_types)::Bool
    (own_types isa AbstractDict && !isempty(own_types)) || return false
    haskey(entry, :ambiguous) && return false
    info = get(structs, key, nothing)
    (info isa AbstractDict && length(get(info, "scopes", ())) > 1) && return false
    facts = get(own_types, key, nothing)
    facts isa AbstractDict || return false
    haskey(facts, "same_as") && return false
    (get(facts, "copy", false) == true || get(facts, "move", false) == true) || return false
    size = get(facts, "size", 0)
    align = get(facts, "align", 0)
    (size isa Integer && size > 0 && align isa Integer && 0 < align <= 16) || return false
    return all(s -> get(facts, s, nothing) isa AbstractString && !isempty(facts[s]),
               ("end_symbol", "copy_symbol", "move_symbol"))
end

# Which destructor a symbol is: `:d1` the complete-object one, `:d2` the
# base-object one, `:d0` the deleting one (it runs `operator delete` on the
# object after ending it), `:other` for a name that is not an Itanium
# destructor's (hand-made metadata).
function _destructor_variant(mangled::AbstractString)::Symbol
    m = match(r"D([012])(?:B[A-Za-z0-9_]+?)?Ev$", mangled)
    return m === nothing ? :other : Symbol("d", m.captures[1])
end

"""
    _choose_destructor!(entry, found, key, structs) -> entry

`entry[:dtor]` from the destructor variants the library defines for the class
(`found`): the one a `jlcs.scope` may call on a temporary, which is an object
in the thunk's frame.

  * `D1`, the complete-object destructor.
  * else `D2`, the base-object destructor, which is the same function for a
    class with no virtual base. An implicit or inline virtual destructor has
    no `D1` symbol at all: clang replaces it by `D2`. With a virtual base
    `D2` takes a VTT the scope has no operand for, and `:no_dtor` says so.
  * never `D0`. The scope used to take the first destructor it met unless a
    `D1` showed up, and `D0` sorts first: `take_k0(K0)` ran `operator delete`
    on the thunk's alloca and aborted (2026-11-18). For a class with `D0`
    alone, `D0` is recorded (the class has a destructor, so it is not passed
    as bytes) with `:no_dtor`, and `value_temporary` refuses the crossing.
"""
function _choose_destructor!(entry::AbstractDict, found::AbstractDict, key::AbstractString, structs)
    if haskey(found, :d1)
        entry[:dtor] = found[:d1]
    elseif haskey(found, :d2)
        entry[:dtor] = found[:d2]
        (haskey(found, :d2_vtt) || FunctionGen._has_virtual_base(key, structs)) &&
            (entry[:no_dtor] = "it has a virtual base and the library defines no complete-object destructor " *
                               "for it (the base-object one takes a VTT)")
    elseif haskey(found, :other)
        entry[:dtor] = found[:other]
    elseif haskey(found, :d0)
        entry[:dtor] = found[:d0]
        entry[:no_dtor] = "the library defines only its deleting destructor, which frees the object " *
                          "and cannot end a temporary"
    end
    return entry
end

# The `struct_definitions` key of the class the demangler spells `cls`: the
# longest `::` suffix that is a key (`_has_receiver` reads it the same way),
# else the bare name's fuzzy match, else `cls` itself for a class with no
# entry (a declaration, a standard-library class).
function _class_table_key(cls::AbstractString, structs)::String
    suffixes = _scope_suffixes(cls)
    for cand in suffixes
        haskey(structs, cand) && return cand
    end
    return something(TypeUtils._fuzzy_struct_lookup(last(suffixes), structs), String(cls))
end

# The declared constructors the build's forced unit was asked to define and
# had nothing to emit for (`inline_constructors`' `forced` rows with `emitted`
# false), by their unified `C4` symbol: `X(const X&) = default` over trivially
# copyable members is one, and has no symbol on any build.
function _unemitted_constructors(metadata)::Set{String}
    out = Set{String}()
    plan = get(metadata, "inline_constructors", nothing)
    plan isa AbstractDict || return out
    for r in get(plan, "forced", ())
        r isa AbstractDict || continue
        get(r, "emitted", nothing) === false && push!(out, String(get(r, "symbol", "")))
    end
    return out
end

"""
    lifetime_callees(metadata, needed_symbols) -> Set{String}

The constructors and destructors the thunks of `needed_symbols` (of every
function, with no manifest) may call for a by-value parameter's temporary:
for each such parameter's class, every symbol `_collect_class_raii` chose
from (`:symbols`), so that dropping one that does not resolve cannot leave
its sibling unchecked. `JITManager._module_callees` adds them to what it
pre-flights: the thunk module names them whether or not they have a thunk of
their own, and ORC blocks on one that does not resolve.
"""
lifetime_callees(metadata, needed_symbols)::Set{String} =
    TypeUtils.with_record_index(() -> _lifetime_callees(metadata, needed_symbols),
                                get(metadata, "struct_definitions", nothing))

function _lifetime_callees(metadata, needed_symbols)::Set{String}
    out = Set{String}()
    class_raii = _collect_class_raii(metadata)
    isempty(class_raii) && return out
    structs = get(metadata, "struct_definitions", Dict{String,Any}())
    for f in get(metadata, "functions", [])
        needed_symbols !== nothing && !(String(get(f, "mangled", "")) in needed_symbols) && continue
        for p in get(f, "parameters", [])
            t = FunctionGen._strip_top_cv(String(get(p, "c_type", "")))
            (isempty(t) || occursin(r"[*&(\[]", _outside_template_args(t))) && continue
            # The class as the thunk generator finds it for this parameter.
            (kind, key) = FunctionGen._table_entry(t, structs)
            life = kind === :layout ? get(class_raii, key, nothing) : nothing
            life === nothing && continue
            # A temporary the wrapper makes (`_caller_temporary`) names no
            # constructor or destructor in the thunk.
            get(life, :temp, "") == "caller" && continue
            union!(out, String.(split(get(life, :symbols, ""), ' '; keepempty = false)))
        end
    end
    return out
end

"""
    undeclared_callees(ir) -> Vector{String}

The symbols the thunk module `ir` calls and never declares, sorted: a
`callee = @s`, a `jlcs.ctor_call @s` or `jlcs.dtor_call @s`, a member of a
scope's `dtors([@s, …])` or an `llvm.call @s`, with no `func.func` or
`llvm.func` of that name in the module. The dialect lowers each of these to
an `llvm.call` of the symbol without looking it up, and MLIR's translation to
LLVM IR dereferences null for one that is not there: a dead process, not an
error. `JITManager.initialize_global_jit` and `ThunkBuilder.build_aot_thunks`
ask before they hand a module over, and refuse it by name.
"""
function undeclared_callees(ir::AbstractString)::Vector{String}
    declared = Set{String}()
    for m in eachmatch(r"(?:func\.func(?: private)?|llvm\.func) @([^\s(]+)\(", ir)
        push!(declared, String(m.captures[1]))
    end
    called = Set{String}()
    for m in eachmatch(r"(?:callee = |jlcs\.[cd]tor_call |llvm\.call )@([^\s(,}\]]+)", ir)
        push!(called, String(m.captures[1]))
    end
    for m in eachmatch(r"dtors\(\[([^\]]*)\]\)", ir)
        for s in eachmatch(r"@([^\s,\]]+)", m.captures[1])
            push!(called, String(s.captures[1]))
        end
    end
    return sort!(collect(setdiff!(called, declared)))
end

# A function definition or declaration at the start of a line, as every pass
# of the module writes one: `func.func @s(`, `func.func private @s(`,
# `llvm.func @s(`. Anchored, so a comment that names one is not counted.
const _FUNC_SYMBOL_LINE = r"^[ \t]*(?:func\.func(?: private)?|llvm\.func) @([^\s(]+)\("m

"""
    module_symbols(ir) -> Set{String}

The function symbols the thunk module text `ir` defines or declares
(`_FUNC_SYMBOL_LINE`). A later pass asks it before it writes a function
another pass may have written already (`generate_stl_thunks`' `declared`).
"""
function module_symbols(ir::AbstractString)::Set{String}
    return Set{String}(String(m.captures[1]) for m in eachmatch(_FUNC_SYMBOL_LINE, ir))
end

"""
    duplicate_symbols(ir) -> Vector{String}

The function symbols the thunk module `ir` defines or declares more than once,
sorted. MLIR refuses such a module whole ("redefinition of symbol named …"),
so every thunk of the library is lost to one of them; the JIT and the AOT
stage ask first and refuse the module naming the symbols
(`JITManager._assert_symbols_unique`, `ThunkBuilder.build_aot_thunks`). Empty
for every module the generator writes: a non-empty answer is a generator bug.
"""
function duplicate_symbols(ir::AbstractString)::Vector{String}
    seen = Set{String}()
    twice = Set{String}()
    for m in eachmatch(_FUNC_SYMBOL_LINE, ir)
        s = String(m.captures[1])
        s in seen ? push!(twice, s) : push!(seen, s)
    end
    return sort!(collect(twice))
end

"""
    _sorted_classes(vtinfo) -> Vector{Pair{String,ClassInfo}}

`vtinfo.classes` by class name. It is a Dict, so iterating it directly ordered
the emitted declarations and type_info ops by hash, which changes with the Julia
release, and let that order decide which class a shared mangled name's vcall
entry came from.
"""
_sorted_classes(vtinfo) = sort!(collect(vtinfo.classes); by = first)

"""
    _has_type_info(class_info) -> Bool

Whether a class gets a `jlcs.type_info`, and so virtual dispatch for its
methods (a `jlcs.vcall` names its class's type_info): a class the DWARF
defines (it has a size) that has data members or virtual methods. The test
was "has data members", which left out every class that adds only methods to
its base, and their virtual methods were called by symbol: `Dog_name(puppy)`
ran `Dog::name` (2026-11-17). An empty tag type and a declaration still get
none.
"""
_has_type_info(class_info) =
    class_info.size != 0 && (!isempty(class_info.members) || !isempty(class_info.virtual_methods))

"""
    _sanitize_mlir_symbol(name) -> String

C++ type name → valid MLIR symbol identifier (shared by type_info emission
and the vcall producer's class_name attr).
"""
function _sanitize_mlir_symbol(name::String)
    mlir_name = replace(name,
        "::" => "_", "<" => "_", ">" => "_", "(" => "_", ")" => "_",
        " " => "", "," => "_", "*" => "Ptr", "&" => "Ref"
    )
    if !isempty(mlir_name) && !isletter(mlir_name[1]) && mlir_name[1] != '_'
        mlir_name = "_" * mlir_name
    end
    if isempty(mlir_name)
        mlir_name = "anonymous_type_$(hash(name))"
    end
    return mlir_name
end

"""
    _vtable_only_vcall(func) -> Union{Nothing,NamedTuple}

The `jlcs.vcall` coordinates of a pure virtual member function's row
(`Compiler._is_vtable_only`): the slot its declaration recorded
(`vtable_slot`), in class-local terms like every other entry of `vcall_info`
(`vtable_offset = 0`, the vptr of the class the wrapper's `this` points at),
and the class as `jlcs.type_info` names it. `nothing` for a row with no slot.
"""
function _vtable_only_vcall(func)
    slot = get(func, "vtable_slot", nothing)
    slot isa Integer || return nothing
    cls = String(get(func, "class", ""))
    isempty(cls) && return nothing
    return (class = _sanitize_mlir_symbol(String(last(_scope_suffixes(cls)))), slot = Int(slot), vtable_offset = 0)
end

"""
    vtable_only_refusal(func, structs, record_abi; class_raii, abi) -> Union{Nothing,String}

Whether the thunk generator emits a thunk for the pure virtual member
function `func` (`nothing`), or why it does not. GeneratorCpp asks before it
binds the thunk: such a function has no symbol, so with no thunk there is
nothing a wrapper could call, and it emits a refusal with this reason.

The answer is the generator's own: the one function is run through
`generate_function_thunks` with the coordinates its row brings, and the
refusal it records, or the thunk it wrote, is read back.
"""
function vtable_only_refusal(func, structs, record_abi;
                             class_raii::Dict{String,Dict{Symbol,String}} = Dict{String,Dict{Symbol,String}}(),
                             abi::Symbol = host_record_abi())
    m = String(get(func, "mangled", ""))
    get(func, "is_vararg", false) == true &&
        return "it is pure virtual and variadic; a call through the vtable cannot forward `...`"
    vc = _vtable_only_vcall(func)
    refused = Dict{String,String}()
    ir = generate_function_thunks(Any[func], structs; may_throw = true, class_raii = class_raii,
                                  vcall_info = vc === nothing ? Dict{String,Any}() : Dict{String,Any}(m => vc),
                                  record_abi = record_abi, abi = abi, refused = refused)
    haskey(refused, m) && return refused[m]
    occursin("func.func @$(FunctionGen.thunk_symbol(m, false))(", ir) && occursin("\"jlcs.vcall\"", ir) ||
        return "the thunk generator wrote no vtable call for it"
    return nothing
end

"""
    static_virtual_call(func, structs, record_abi; class_raii, abi) -> Bool

Whether the thunk generator, given a vtable slot for the virtual member
function `func`, still writes a call by symbol: `p->Class::f()`, which runs
`Class::f` whatever the dynamic type of the object `this` points at. That is
the case for a signature a `jlcs.vcall` does not carry (a record by value in
either direction, a class with a destructor by value); a pure virtual row
(`Compiler._is_vtable_only`) is asked as if it had a symbol. `false` where
the call is a `jlcs.vcall`, and where no thunk is written at all (a refusal:
nothing is called).

The answer is the generator's own, as for `vtable_only_refusal`: the one
function is run through `generate_function_thunks` with a slot. The build
asks it to choose the virtual members that get a function of the forced unit
making the call through the vtable (`Compiler._virtual_dispatch_plan`), and
GeneratorCpp asks it of the ones still called by symbol, which the wrap names.
"""
function static_virtual_call(func, structs, record_abi;
                             class_raii::Dict{String,Dict{Symbol,String}} = Dict{String,Dict{Symbol,String}}(),
                             abi::Symbol = host_record_abi())::Bool
    m = String(get(func, "mangled", ""))
    isempty(m) && return false
    get(func, "is_vararg", false) == true && return false
    cls = String(get(func, "class", ""))
    isempty(cls) && return false
    row = Compiler._is_vtable_only(func) ? merge(Dict{String,Any}(func), Dict{String,Any}("vtable_only" => false)) : func
    vc = (class = _sanitize_mlir_symbol(String(last(_scope_suffixes(cls)))),
          slot = Int(something(get(func, "vtable_slot", nothing), 0)), vtable_offset = 0)
    refused = Dict{String,String}()
    ir = generate_function_thunks(Any[row], structs; may_throw = true, class_raii = class_raii,
                                  vcall_info = Dict{String,Any}(m => vc), record_abi = record_abi,
                                  abi = abi, refused = refused)
    haskey(refused, m) && return false
    occursin("func.func @$(FunctionGen.thunk_symbol(m, false))(", ir) ||
        occursin("func.func @$(FunctionGen.thunk_symbol(m, true))(", ir) || return false
    return !occursin("\"jlcs.vcall\"", ir)
end

"""
    generate_type_info_ir(class_name::String, info::ClassInfo, vtable_addr::UInt64;
                          destructor::String="") -> String

Generate JLCS type_info operation for a class. `destructor` is the
DWARF-resolved complete-object destructor symbol (empty when none exists).
"""
function generate_type_info_ir(class_name::String, info::DWARFParser.ClassInfo, vtable_addr::UInt64;
                               destructor::String="")
    mlir_name = _sanitize_mlir_symbol(class_name)

    # Build field types and offsets lists
    field_types = String[]
    field_offsets = Int[]
    
    # 1. Add vtable pointer if present (usually at offset 0)
    # We check if info.vtable_ptr_offset is valid (e.g. 0).
    # Some classes might not have vtable.
    has_vptr = !isempty(info.virtual_methods)
    
    # We need to sort members by offset to ensure correct order?
    # !jlcs.c_struct takes lists, so order matters for the list, but offsets are explicit.
    # However, for readability, sorting is good.
    sorted_members = sort(info.members, by = m -> m.offset)
    
    # Explicitly add members
    for m in sorted_members
        mlir_t = map_cpp_type(m.type_name)
        # Convert bare named struct references (!llvm.struct<"Name">) to aliases (!Struct_Name)
        # because bare named struct refs are only valid in recursive struct contexts in MLIR
        if startswith(mlir_t, "!llvm.struct<\"") && endswith(mlir_t, "\">")
            s_name = something(mlir_struct_name(mlir_t), mlir_t[15:end-2])
            safe_name = alias_safe_name(s_name)
            mlir_t = "!Struct_$(safe_name)"
        end
        push!(field_types, mlir_t)
        push!(field_offsets, m.offset)
    end
    
    # If we have a vptr but no member covering it (usually implicit), we should probably add it?
    # DWARF usually exposes vptr as a member like "_vptr$Shape" or similar.
    # Our DWARFParser handles it.
    # If not found in members, and we expect one...
    # Let's rely on what DWARFParser gives us.
    #
    # Except for a class that adds no data members at all (a subclass adding
    # only methods, an interface implementation): its DIE has no member, the
    # vptr is its primary base's, and `[]` is not a field list the dialect
    # parses. Such a class is described by the one field it is dispatched
    # through, the vptr (`_has_type_info`).
    if isempty(field_types) && has_vptr
        push!(field_types, "!llvm.ptr")
        push!(field_offsets, info.vtable_ptr_offset)
    end

    field_types_str = join(field_types, ", ")
    # fieldOffsets is an ArrayAttr — parser calls FieldParser<ArrayAttr>::parse after consuming
    # the outer '[', so it needs a full MLIR attribute: [N : i64, ...] inside the outer brackets.
    field_offsets_attr = "[" * join(["$(o) : i64" for o in field_offsets], ", ") * "]"

    # Supertype (primary base) — kept for single-inheritance consumers
    super_type = isempty(info.base_classes) ? "" : info.base_classes[1]

    # Construct the CStruct type string
    # !jlcs.c_struct<"Name", [T1, T2], [[O1 : i64, O2 : i64]], packed = false>
    struct_type_str = "!jlcs.c_struct<$(mlir_string_literal(class_name)), [$(field_types_str)], [$(field_offsets_attr)], packed = false>"

    # Base tables: non-virtual bases carry static subobject offsets in
    # baseNames/baseOffsets; virtual bases have NO static offset (it is
    # vtable-resident) and go in vbaseNames/vbaseVtableOffsets, recording the
    # negative byte position of the vbase-offset entry relative to the vtable
    # address point — the coordinate a dynamic upcast reads through the vptr.
    base_table = ""
    if !isempty(info.base_classes)
        nv_names = String[]; nv_offs = Int[]
        vb_names = String[]; vb_offs = Int[]
        for (i, b) in enumerate(info.base_classes)
            if info.virtual_bases[i]
                # Only representable with a parsed vtable coordinate
                if info.vbase_vtable_offsets[i] != 0
                    push!(vb_names, b); push!(vb_offs, info.vbase_vtable_offsets[i])
                else
                    @warn "Class $(class_name): virtual base $(b) has no resolvable vbase vtable offset — omitted from type_info"
                end
            else
                push!(nv_names, b); push!(nv_offs, info.base_offsets[i])
            end
        end
        parts = String[]
        if !isempty(nv_names)
            push!(parts, "baseNames = [$(join(["\"$(n)\"" for n in nv_names], ", "))]")
            push!(parts, "baseOffsets = [$(join(["$(o) : i64" for o in nv_offs], ", "))]")
        end
        if !isempty(vb_names)
            push!(parts, "vbaseNames = [$(join(["\"$(n)\"" for n in vb_names], ", "))]")
            push!(parts, "vbaseVtableOffsets = [$(join(["$(o) : i64" for o in vb_offs], ", "))]")
        end
        isempty(parts) || (base_table = " {$(join(parts, ", "))}")
    end

    ir = """
  jlcs.type_info "$(mlir_name)", $(struct_type_str), "$(super_type)", "$(destructor)"$(base_table) """

    return ir
end

"""
    generate_virtual_method_ir(method::VirtualMethod, addr::UInt64) -> String

Generate IR for a virtual method declaration.
"""
function generate_virtual_method_ir(method::DWARFParser.VirtualMethod, addr::UInt64)
    # The actual C++ function we want to call
    call_target = method.mangled_name
    
    # The MLIR wrapper function name (must not conflict with the call target)
    mlir_name = "thunk_$(call_target)"
    
    (ret_type, arg_types_str) = get_llvm_signature(method)
    
    arg_names = ["%arg$i" for i in 0:length(method.parameters)]
    arg_sig_parts = ["$(arg_names[i]): $(t)" for (i, t) in enumerate(split(arg_types_str, ", "))]
    
    args_sig = "(" * join(arg_sig_parts, ", ") * ")"
    args_vals = "(" * join(arg_names, ", ") * ")"
    call_sig = "(" * arg_types_str * ")"
    
    call_stmt = ret_type == "" ? 
        "llvm.call @$(call_target)$(args_vals) : $(call_sig) -> ()" : 
        "%result = llvm.call @$(call_target)$(args_vals) : $(call_sig) -> $(ret_type)"
    
    return_stmt = ret_type == "" ? "return" : "return %result : $(ret_type)"

    body = """
  func.func @$(mlir_name)$(args_sig) -> $(ret_type == "" ? "()" : ret_type) {
    $(call_stmt)
    $(return_stmt)
  }"""

    return body
end

"""
    generate_jlcs_ir(vtinfo::VtableInfo, metadata::Any=Dict()) -> String

Generate complete JLCS MLIR module from vtable information and metadata.
Every record is looked up in one index of the metadata's (`with_record_index`).
"""
generate_jlcs_ir(vtinfo::DWARFParser.VtableInfo, metadata::Any=Dict();
                 needed_symbols::Union{Set{String}, Nothing}=nothing,
                 abi::Symbol=host_record_abi()) =
    TypeUtils.with_record_index(() -> _generate_jlcs_ir(vtinfo, metadata, needed_symbols, abi),
                                get(metadata, "struct_definitions", nothing))

function _generate_jlcs_ir(vtinfo::DWARFParser.VtableInfo, metadata,
                           needed_symbols::Union{Set{String}, Nothing}, abi::Symbol)
    io = IOBuffer()

    println(io, "// JLCS IR - Generated from DWARF debug info")
    println(io, "// Universal FFI via MLIR Dialects")
    println(io, "")

    # 1. Generate Struct Definitions (Aliases & Registration)
    if haskey(metadata, "struct_definitions")
        (aliases_ir, regs_ir) = generate_struct_definitions(metadata["struct_definitions"])
        println(io, aliases_ir)
        println(io, "")
    else
        regs_ir = ""
    end

    println(io, "module {")

    if !isempty(regs_ir)
        println(io, regs_ir)
    end

    # 1b. Exception handling helper declarations (for C++ projects)
    lang = get(metadata, "language", "")
    is_cpp = lang in ("c++", "cpp", "cxx") ||
             (haskey(metadata, "functions") && any(f -> get(f, "is_method", false) ||
              startswith(get(f, "mangled", ""), "_Z"), get(metadata, "functions", [])))
    if is_cpp
        println(io, "  // Exception handling helper declarations")
        # Must name the SAME personality the dialect's lowering emits
        # (kCxxPersonality in src/mlir/impl/JLCSPasses.cpp). Itanium unwinding
        # calls it `__gxx_personality_v0`; mingw-w64 x86-64 unwinds with SEH and
        # calls it `__gxx_personality_seh0`, and the Windows C++ runtime exports
        # only the latter — declaring v0 there leaves one undefined symbol at
        # link time and nothing else to go on.
        println(io, "  llvm.func @$(CXX_PERSONALITY)(...) -> i32")
        println(io, "  llvm.func @__cxa_begin_catch(!llvm.ptr) -> !llvm.ptr")
        println(io, "  llvm.func @__cxa_end_catch()")
        println(io, "  llvm.func @jlcs_set_pending_exception(!llvm.ptr)")
        println(io, "  llvm.func @jlcs_catch_current_exception() -> !llvm.ptr")
        println(io, "")
    end

    # 2. External Dispatch Declarations (Virtual Methods)
    # Each callee must be declared exactly once, with the op type its caller
    # needs. Two later passes declare callees:
    #   • the vtable vmethod-IR pass emits `llvm.call @X`, needing `llvm.func @X`
    #     (these symbols — `gen_pre` below — are the ones THIS loop must declare);
    #   • the function-thunk pass emits `func.func private @X` + `jlcs.try_call`
    #     (these — `fthunk_decls` — own their own declaration).
    # The two sets are mutually exclusive. Declaring an `fthunk_decls` symbol here
    # too produces a redefinition with a conflicting arity; so skip those. (The
    # vmethod-IR pass and function-thunk filter below replicate this same gating.)
    # Virtual methods the WRAPPER needs must go through the function-thunk
    # pass: the generated wrapper dispatches Tier 2 via
    # JITManager.invoke("_mlir_ciface_<mangled>_thunk", ...), and only
    # FunctionGen emits that ciface convention. The legacy vmethod-IR pass
    # emits `thunk_<mangled>` direct-call wrappers no wrapper ever looks up —
    # every virtual instance method was silently uncallable through invoke()
    # until the MI fixture drove one (2026-07-17). Note the resulting call is
    # the statically-named class's implementation (`p->Base2::get_b()`
    # semantics); override-honoring dispatch is the future vcall producer.
    # WHAT THE WRAPPER CAN BIND — the routing key, and it must have an answer
    # even with no manifest.
    #
    # A manifest is the exact set the wrapper emitted, so prefer it. AOT always
    # has it now (wrap's last stage passes the set it derived); the JIT path of
    # a wrapper loaded without a manifest does not. AOT used to run at build,
    # before any wrap, so a cold build had none —
    # and `needed_symbols === nothing` used to mean "no virtual is
    # wrapper-needed", sending every one of them to the legacy vmethod pass.
    # That is backwards: absent a manifest the best available proxy is
    # metadata's own function list, which is precisely the collection
    # GeneratorCpp iterates when deciding what to emit. Anything in it is a
    # function the wrapper may bind, and a bound virtual needs FunctionGen's
    # ciface convention.
    #
    # What legitimately stays in `gen_pre` either way: virtuals with an address
    # that are NOT in the function list — inherited `std::exception::what`, D4
    # deleting destructors, `std::type_info` members. Those are reached through
    # the vtable internally and never become API, so the legacy declaration is
    # all they need.
    wrappable = needed_symbols !== nothing ? needed_symbols :
        Set{String}(get(f, "mangled", "") for f in get(metadata, "functions", []))

    gen_pre = Set{String}()
    for (class_name, class_info) in _sorted_classes(vtinfo)
        _has_type_info(class_info) || continue
        for method in class_info.virtual_methods
            get(vtinfo.method_addresses, method.mangled_name, UInt64(0)) == 0 && continue
            method.mangled_name in wrappable && continue
            push!(gen_pre, method.mangled_name)
        end
    end
    fthunk_decls = Set{String}()
    for f in get(metadata, "functions", [])
        m = get(f, "mangled", "")
        isempty(m) && continue
        m in gen_pre && continue
        # The EH prologue already declared these as `llvm.func`; a second
        # declaration as `func.func private` is a redefinition and MLIR rejects
        # the entire module. See EH_RUNTIME_SYMBOLS — they only reach metadata
        # on a target that links its C++ runtime statically, i.e. mingw-w64.
        m in EH_RUNTIME_SYMBOLS && continue
        needed_symbols !== nothing && !(m in needed_symbols) && continue
        get(f, "is_vararg", false) && continue
        # An owner's constructor or destructor merged in for RAII
        # (`apply_type_imports!`) is called, never wrapped.
        get(f, "imported_raii", false) == true && continue
        push!(fthunk_decls, m)
    end
    println(io, "  // External Dispatch Declarations (Virtual Methods)")
    # One symbol can be listed in more than one class's `virtual_methods` — the
    # same override reachable through two vtables — and this loop walks classes,
    # not symbols. So the "declared exactly once" invariant stated above needs a
    # set to hold it; `fthunk_decls` only excludes the OTHER pass's symbols, and
    # says nothing about this loop repeating itself.
    #
    # `needed_symbols` was hiding it. With a manifest, most of these land in
    # `fthunk_decls` and get skipped here, so a repeat needs two vtable listings
    # AND absence from the manifest. The AOT path passes no manifest and the
    # whole class became reachable: llamacpp emitted
    # `llm_graph_input_dsv4::set_input` and `::can_reuse` twice each and MLIR
    # rejected the module outright — `redefinition of symbol named …`, no
    # thunks library, at a scale tinyxml2's 283 functions never reached.
    #
    # Deduping by NAME is safe here and was checked rather than assumed: both
    # llamacpp pairs are byte-identical declarations, same arity and same types.
    # A genuine signature conflict would be a different bug and must not be
    # silently collapsed, so it is reported instead.
    declared_vmethods = Dict{String,String}()
    for (class_name, class_info) in _sorted_classes(vtinfo)
        for method in class_info.virtual_methods
             method_addr = get(vtinfo.method_addresses, method.mangled_name, UInt64(0))
             if method_addr != 0
                 dispatch_name = "$(method.mangled_name)"
                 dispatch_name in fthunk_decls && continue
                 (ret_type, arg_types) = get_llvm_signature(method)

                 decl_ret = ret_type == "" ? "!llvm.void" : ret_type
                 decl = "($(arg_types)) -> $(decl_ret)"
                 prev = get(declared_vmethods, dispatch_name, nothing)
                 if prev !== nothing
                     prev == decl || @warn(
                         "Virtual method declared with conflicting signatures; " *
                         "keeping the first. This is a metadata bug, not a duplicate.",
                         symbol = dispatch_name, kept = prev, discarded = decl)
                     continue
                 end
                 declared_vmethods[dispatch_name] = decl
                 println(io, "  llvm.func @$(dispatch_name)$(decl)")
             end
        end
    end
    println(io, "")

    # Per-class RAII symbols (destructor + copy ctor) resolved once from DWARF.
    # Drives type_info's destructorName and the scope-RAII producer in FunctionGen.
    class_raii = _collect_class_raii(metadata)

    # 3. Generate Type Info & VMethods
    generated_symbols = Set{String}()

    for (class_name, class_info) in _sorted_classes(vtinfo)
        # Declarations and classes with neither members nor virtual methods
        # (empty tag types, stdlib internals, etc.) get none.
        _has_type_info(class_info) || continue

        # vtable_addr might be useful metadata, but TypeInfoOp doesn't store it in the new format.
        # We could add it as an attribute if needed.
        vtable_addr = get(vtinfo.vtable_addresses, class_name, UInt64(0))

        class_dtor = get(get(class_raii, class_name, Dict{Symbol,String}()), :dtor, "")
        println(io, generate_type_info_ir(class_name, class_info, vtable_addr; destructor=class_dtor))
        println(io, "")

        for method in class_info.virtual_methods
            method_addr = get(vtinfo.method_addresses, method.mangled_name, UInt64(0))
            if method_addr != 0
                # Wrapper-needed methods are FunctionGen's (ciface thunks) —
                # emitting the legacy thunk here would llvm.call a symbol whose
                # declaration now belongs to the function-thunk pass.
                method.mangled_name in fthunk_decls && continue
                # Same reason the declaration loop above needs a set: one symbol
                # can be listed in several classes' `virtual_methods`, and this
                # walks classes. `generated_symbols` was already being filled
                # here — but only READ by the function-thunk filter below, so it
                # stopped that pass repeating this one's work while doing
                # nothing about this one repeating itself. Emitting
                # `thunk_<mangled>` twice is a redefinition and MLIR rejects the
                # whole module.
                method.mangled_name in generated_symbols && continue
                println(io, generate_virtual_method_ir(method, method_addr))
                println(io, "")
                push!(generated_symbols, method.mangled_name)
            end
        end
    end

    # 4. Generate Function Thunks (for regular functions)
    if haskey(metadata, "functions")
        structs_meta = get(metadata, "struct_definitions", Dict())
        # Filter out functions already generated by VtableGen, and (when a
        # thunk manifest is present) functions the wrapper doesn't need thunks for.
        filtered_functions = filter(metadata["functions"]) do f
            m = get(f, "mangled", "")
            m in generated_symbols && return false
            # The EH prologue already declared these as `llvm.func`. Emitting a
            # thunk gives them a second declaration as `func.func private`, and
            # MLIR rejects the ENTIRE module — "redefinition of symbol named
            # …" — so nothing lowers. They reach metadata only where the C++
            # runtime is linked statically into the binary, which is what
            # mingw-w64 does; on Linux they live in a shared libstdc++ and never
            # appear in the wrapped library's own DWARF. See EH_RUNTIME_SYMBOLS.
            m in EH_RUNTIME_SYMBOLS && return false
            needed_symbols !== nothing && !(m in needed_symbols) && return false
            get(f, "imported_raii", false) == true && return false   # see `apply_type_imports!`
            return true
        end

        # Detect if project is C++ (may throw exceptions unless noexcept)
        lang = get(metadata, "language", "")
        is_cpp = lang in ("c++", "cpp", "cxx") ||
                 any(f -> get(f, "is_method", false) || startswith(get(f, "mangled", ""), "_Z"), filtered_functions)

        # Virtual-dispatch table for the vcall producer: mangled symbol →
        # class-LOCAL dispatch coordinates. DWARF's DW_AT_vtable_elem_location
        # is the slot in the DECLARING class's own primary vtable (Itanium
        # even re-homes overrides of non-primary-base methods into the
        # derived class's primary vtable — verified against dwarfdump
        # 2026-07-17), and every ClassName_method wrapper takes a
        # ClassName-relative `this` — so vtable_offset = the class's vptr
        # offset (0 under Itanium) and this_offset = 0, always. MI callers
        # upcast first (as_Base2), and the vtable entries' own thunks handle
        # any further adjustment. Destructors are EXCLUDED: Managed
        # finalizers and the RAII producer require exact-class direct calls,
        # not dynamic dispatch.
        vcall_info = Dict{String, NamedTuple{(:class, :slot, :vtable_offset), Tuple{String,Int,Int}}}()
        for (class_name, class_info) in _sorted_classes(vtinfo)
            _has_type_info(class_info) || continue
            cls_sym = _sanitize_mlir_symbol(class_name)
            for method in class_info.virtual_methods
                method.slot < 0 && continue
                startswith(method.name, "~") && continue
                isempty(method.mangled_name) && continue
                vcall_info[method.mangled_name] =
                    (class = cls_sym, slot = method.slot,
                     vtable_offset = class_info.vtable_ptr_offset)
            end
        end

        # A pure virtual member function's row brings its own coordinates
        # (`_vtable_only_vcall`): it has no symbol, so the thunk generator
        # must not depend on the scan above having listed it.
        for f in filtered_functions
            Compiler._is_vtable_only(f) || continue
            vc = _vtable_only_vcall(f)
            vc === nothing || (vcall_info[String(get(f, "mangled", ""))] = vc)
        end

        # `predeclared`: the callees another pass of this module declares (the
        # legacy virtual-method declarations above, the STL thunks' below), so
        # a by-value temporary's constructor or destructor among them is not
        # declared a second time. The function-thunk pass knows its own: a
        # callee with a thunk here is declared by that thunk, and a second
        # `func.func private` of one symbol is a redefinition that takes every
        # thunk of the library with it.
        predeclared = Set{String}(keys(declared_vmethods))
        for (_, methods) in get(metadata, "stl_methods", Dict{String,Any}()), m in methods
            haskey(STLContainerGen.STL_METHOD_SIGNATURES, String(get(m, "method", ""))) &&
                push!(predeclared, String(get(m, "mangled", "")))
        end
        println(io, generate_function_thunks(filtered_functions, structs_meta;
                                             may_throw=is_cpp, class_raii=class_raii,
                                             vcall_info=vcall_info,
                                             record_abi=get(metadata, "record_abi", Dict{String,Any}()),
                                             abi=abi, predeclared=predeclared))
    end

    # 5. Generate STL Container Accessor Thunks. A method another pass wrote
    # already (a `[types] templates` class's destructor that is also a library
    # function with a thunk) is left to that pass: a second `func.func` of one
    # symbol fails the whole module.
    if haskey(metadata, "stl_methods") && !isempty(metadata["stl_methods"])
        so_far = String(take!(io))
        print(io, so_far)
        written = module_symbols(so_far)
        println(io, generate_stl_thunks(metadata["stl_methods"], metadata; declared = written))
    end

    # 6. Generate strided array-view accessor thunks for fixed-size array members
    if haskey(metadata, "struct_definitions")
        av_ir = generate_array_view_thunks(metadata["struct_definitions"];
                                           needed_symbols=needed_symbols)
        isempty(av_ir) || println(io, av_ir)
    end

    println(io, "}")

    ir = String(take!(io))

    # Bodyless named-struct refs (`!llvm.struct<"X">`) leak in from the
    # get_llvm_signature path (dispatch decls / vmethod bodies), which — unlike
    # FunctionGen — doesn't resolve struct types to a bodied form. These appear in
    # LLVM-dialect ops (`llvm.func`/`llvm.call`), so they must become a literal
    # LLVM struct (`!llvm.struct<(…)>`) — NOT the `!Struct_X` jlcs alias, which is
    # a `!jlcs.c_struct` and is rejected as an `llvm.func` result. Resolve known
    # by-value structs to their LLVM-equivalent; degrade unknown/opaque to
    # !llvm.ptr. Skip alias-definition lines (`!Struct_X = …`), whose recursive
    # forward-refs are legitimately bodyless.
    struct_defs = get(metadata, "struct_definitions", Dict())
    llvm_struct_of(name::AbstractString) = haskey(struct_defs, String(name)) ?
        StructGen.get_llvm_equivalent_type_string(String(name), struct_defs[String(name)], struct_defs) : "!llvm.ptr"
    ir = join(map(split(ir, '\n')) do ln
        (startswith(lstrip(ln), "!Struct_") && occursin(" = ", ln)) && return ln
        replace(ln, r"!llvm\.struct<\"([A-Za-z0-9_]+)\">" =>
                    m -> llvm_struct_of(match(r"\"([A-Za-z0-9_]+)\"", m).captures[1]))
    end, '\n')

    # Sanitize dangling struct-alias references. Member rewriting in
    # generate_type_info_ir emits `!Struct_<name>` for any named-struct field,
    # but opaque/incomplete structs (e.g. glibc's `__off_t` pulled in via FILE*)
    # never get an alias definition (StructGen emits them as `opaque>` and skips
    # the alias). A reference with no definition makes MLIR reject the whole
    # module ("undefined symbol alias id"). Mirror StructGen's fallback: any
    # `!Struct_*` that isn't actually defined here degrades to `!llvm.ptr`.
    defined_aliases = Set{String}()
    for m in eachmatch(r"(!Struct_[A-Za-z0-9_]+)\s*=", ir)
        push!(defined_aliases, m.captures[1])
    end
    ir = replace(ir, r"!Struct_[A-Za-z0-9_]+" =>
                     s -> s in defined_aliases ? s : "!llvm.ptr")

    # println("DEBUG: Generated IR:\n$ir")
    return ir
end

end # module JLCSIRGenerator
