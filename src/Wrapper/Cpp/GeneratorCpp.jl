"""
    _bare_type_name_cpp(cls) -> String

Innermost `::` component of a scope, template arguments removed:
`std::vector<int, std::allocator<int> >` → `vector`. Angle-bracket aware, so a
separator inside `<>` is not a cut point.
"""
function _bare_type_name_cpp(cls::AbstractString)::String
    depth = 0
    last_sep = 0
    i = firstindex(cls)
    n = lastindex(cls)
    while i <= n
        c = cls[i]
        if c == '<'
            depth += 1
        elseif c == '>'
            depth = max(0, depth - 1)
        elseif depth == 0 && c == ':' && i < n && cls[nextind(cls, i)] == ':'
            i = nextind(cls, i)
            last_sep = i
        end
        i = nextind(cls, i)
    end
    inner = last_sep == 0 ? cls : cls[nextind(cls, last_sep):end]
    j = findfirst('<', inner)
    return String(strip(j === nothing ? inner : inner[1:prevind(inner, j)]))
end

"""
    _is_ctor_or_dtor_cpp(class_name, func_name) -> Bool

True when the function is a constructor or destructor — which has a `this`
receiver by definition, whether or not its class reached `struct_types`.

**Mirror of `FunctionGen._is_ctor_or_dtor`; the two MUST agree**, because they
decide the same argument array from opposite ends of the pipeline. The
duplication is deliberate (generator isolation); the protection is
`test_symbol_hygiene.jl` §"Both receiver gates agree", which runs both over
every Hub package's metadata.

A destructor's name starts with `~`; a constructor's name equals its class's
bare name, and a member function may not share its class's name — so neither
test can fire on a free function, which is the direction that would shift
arguments.
"""
function _is_ctor_or_dtor_cpp(class_name::AbstractString, func_name::AbstractString)::Bool
    (isempty(class_name) || isempty(func_name)) && return false
    startswith(func_name, "~") && return true
    return func_name == _bare_type_name_cpp(class_name)
end

"Whether a `std::vector`'s element spelling (`bool`, `bool, std::allocator<bool> `) is `bool`: the bit-packed specialization."
_is_bool_vector_element(elem_cpp::AbstractString) = occursin(r"^\s*bool\s*(?:,|$)", elem_cpp)

"""
    _stl_vector_element_type(elem_cpp, defined_struct_names, infer) -> Union{String,Nothing}

The Julia type a `CppVector` holds for a `std::vector<elem_cpp>`: the struct
this module emitted for a record element (its innermost scope sanitized the
way records are named: `Clipper2Lib::Point<long>` → `Point_long`), else what
the registry infers for a scalar (`infer`), and `nothing` when neither gives a
type with a layout (`_UnsafeUnknown`, `Any`, a name nothing emitted).
"""
function _stl_vector_element_type(elem_cpp::AbstractString, defined_struct_names, infer)::Union{Nothing,String}
    bare = _cpp_innermost_scope(String(elem_cpp))
    for candidate in (_sanitize_cpp_type_name(bare), _sanitize_cpp_type_name(String(elem_cpp)))
        candidate in defined_struct_names && return candidate
    end
    jt = String(infer(String(elem_cpp)))
    (jt in ("Any", "_UnsafeUnknown", "") || startswith(jt, "Ptr{Cvoid}")) && return nothing
    occursin(r"[{}]", jt) && return jt                   # a composed type resolves through its parts
    (jt in defined_struct_names || isdefined(Base, Symbol(jt)) || isdefined(Core, Symbol(jt))) && return jt
    return nothing
end

"""
    _cpp_innermost_scope(cls) -> String

Last `::`-separated component of `cls`, at angle-bracket depth 0, **keeping**
template arguments: `ggml::cpu::repack::tensor_traits<block_q4_0, 8l>` →
`tensor_traits<block_q4_0, 8l>`.

Distinct from [`_bare_type_name_cpp`], which additionally strips the template
arguments. Both spellings are needed and they are not interchangeable: this one
is looked up in `struct_types` (which is keyed on raw DWARF names, template
arguments and all), while the stripped one is what a constructor is *named*.
Conflating them is exactly what made the first draft of the agreement test
report 26 phantom disagreements on llamacpp's `tensor_traits` instantiations.
"""
function _cpp_innermost_scope(cls::AbstractString)::String
    depth = 0
    last_sep = 0
    i = firstindex(cls)
    n = lastindex(cls)
    while i <= n
        c = cls[i]
        if c == '<'
            depth += 1
        elseif c == '>'
            depth = max(0, depth - 1)
        elseif depth == 0 && c == ':' && i < n && cls[nextind(cls, i)] == ':'
            i = nextind(cls, i)
            last_sep = i
        end
        i = nextind(cls, i)
    end
    return String(last_sep == 0 ? cls : cls[nextind(cls, last_sep):end])
end

"""
    _cpp_this_param(class_name, func_name, struct_types) -> Dict | Nothing

The C++ wrapper's receiver gate: the synthesized `this` parameter for a method
whose DWARF entry omits it, or `nothing` when no receiver should be added.

**This is the whole gate, in one place.** It used to be inlined in the emission
loop, which meant the only way to test it was to re-implement it — a third copy
of a decision that already exists twice, in a codebase whose worst outbreak
(Dear ImGui, 788 thunks) came from exactly two copies drifting. It is called by
the emission loop and by `test_symbol_hygiene.jl`, so the test exercises the
shipping code rather than a paraphrase of it.

The receiver is synthesized when EITHER:

  * the class is a known aggregate — checked under both the raw DWARF spelling
    (`Box<double>`, which is how `struct_types` is keyed) and the sanitized one
    (`Box_double`); without the raw check, template-class methods never get a
    receiver; or
  * the function is a constructor or destructor, which has one by definition.
    `struct_types` is NOT a complete list of the library's classes — a
    .cpp-local polymorphic class gets no type DIE — so box2d's seven internal
    contact subclasses were emitting zero-argument destructors (2026-08-13).

An unknown class has no emitted Julia type, so the receiver is typed
`Ptr{Cvoid}` rather than `Ptr{<undeclared name>}`: ABI-identical (both relax to
`::Any` in the signature, and `_assert_wrapper_loadable` would refuse the
undeclared spelling if it ever reached a ccall tuple).

Must agree with `FunctionGen._has_receiver` on every input.
"""
const _INTEGER_CTYPES = ("Cint", "Cuint", "Clong", "Culong", "Cshort", "Cushort",
                         "Clonglong", "Culonglong", "Csize_t", "Cssize_t", "Cchar")
const _NO_FORMS = String[]
const _NO_POSITIONS = Set{Int}()
const _NO_LEVELS = Dict{Int,Symbol}()

"""
    _tier2_invoke_args(names, ctypes, needs_conversion, enum_base) -> Vector{String}

The argument list of a Tier 2 `invoke`. A thunk slot points at the argument's
storage and the thunk loads the C parameter's width from it, so an integer
narrower than its C type must be widened BEFORE it is boxed: `Ref(Int8(-1))`
holds one byte, and an `int` parameter reads three more past it (pugixml's
`as_int(attr, Int8(-1))` answered a different number on every call,
2026-11-03). `ccall` converts to the declared C type itself; a thunk cannot,
so the emitted body does — `Cint(def)` for a parameter in `_INTEGER_CTYPES`
(the ones declared `::Integer`) and for a `double` or `float` that takes more
than its C type (`_real_levels`), and the `@enum`'s base type for an emitted
enum, which the enum value and any Integer both convert to. `Bool`, floats
declared at their exact type and records by value cross as they are.

A pointer position (`pointer_types[i]`, from `_pointer_arg_type`: a pointer, a
reference, a `this`, a `char*`, a container the thunk takes by address) is
converted too, with `JITManager.pointer_arg(<declared type>, x)`: the thunk
dereferences what its slot holds, and `invoke` cannot tell a pointer position
from a value's, so the body says which it is and the conversion refuses what
is not a pointer to it.
"""
function _tier2_invoke_args(names, ctypes, needs_conversion, enum_base,
                            pointer_types = fill(nothing, length(names)))
    [needs_conversion[i] ? _integer_arg_conversion(ctypes[i], names[i]) :
     haskey(enum_base, ctypes[i]) ? "$(enum_base[ctypes[i]])($(names[i]))" :
     pointer_types[i] !== nothing ? "RepliBuild.JITManager.pointer_arg($(pointer_types[i]), $(names[i]))" :
     names[i]
     for i in eachindex(names)]
end

"""
    _virtual_object_text(arg, func, demangled, made_types) -> String

`arg`, the object's place in the argument list of a call through the vtable
(`_tier2_invoke_args`'s `pointer_arg(P, x)`), inside the check that refuses an
object no constructor has run on (`JITManager.virtual_object`): with the
function's C++ name, and the owning type that makes such an object where the
module has one (`made_types`). Any other text is given back as it is.
"""
@noinline function _virtual_object_text(arg::AbstractString, func, demangled, made_types)::String
    startswith(arg, "RepliBuild.JITManager.pointer_arg(") || return String(arg)
    name = _sanitize_cpp_type_name(_cpp_innermost_scope(String(get(func, "class", ""))))
    vd = get(func, "virtual_dispatch", nothing)
    null = vd isa AbstractDict && get(vd, "ends", "") == "delete" ? "; null = true" : ""
    return "RepliBuild.JITManager.virtual_object($arg, $(repr(String(demangled))), " *
           "$(repr(name in made_types ? "Managed$name" : ""))$null)"
end

"""
    _caller_made_class(c_type, class_raii, structs, record_abi) -> Bool

Whether a by-value parameter of C type `c_type` is a class whose temporary
the WRAPPER makes (`class_raii`'s `"caller"`,
`JLCSIRGenerator._caller_temporary`): the library defines no copy or move
constructor a caller may use, and the build compiled the type's own. The
thunk then takes the temporary's address as it stands, so the body makes it
with `CxxObjects.byvalue` and ends it after the call. The class is found as
the thunk generator finds it (`FunctionGen.by_value_crossing`).
"""
@noinline function _caller_made_class(c_type::AbstractString, class_raii, structs, record_abi)::Bool
    isempty(class_raii) && return false
    (kind, key) = JLCSIRGenerator.FunctionGen.by_value_crossing(String(c_type), structs, record_abi; class_raii)
    kind === :layout || return false
    life = get(class_raii, key, nothing)
    return life isa AbstractDict && get(life, :temp, "") == "caller"
end

"""
    _unmade_class_trap(julia_name, demangled, own_plans, params) -> Union{Nothing,String}

The refusal for a function one of whose by-value class parameters the thunk
takes by the address of a temporary the wrapper makes (`_caller_made_class`)
where the wrapper has nothing to make it from (`:unmade`: the position takes
a string, a `std::function` or an array, or its size or alignment is one it
cannot hold). `nothing` when there is none.
"""
@noinline function _unmade_class_trap(julia_name, demangled, own_plans, params)
    for (i, p) in enumerate(own_plans)
        (p isa Tuple && p[1] === :unmade) || continue
        ct = i <= length(params) ? String(get(params[i], "c_type", "?")) : "?"
        return "ABI Safety Trap: cannot call '$julia_name' ($demangled). It takes `$ct` by value, " *
               "whose temporary the library cannot make (it does not define the constructor C++ " *
               "would copy or move it with) and this wrapper has no way to make from what it is " *
               "given. Keep the function out with [wrap] exclude_symbols, or wrap a shim that " *
               "takes the record by pointer."
    end
    return nothing
end

"""
    _by_address_ctype(ctype, c_type; object_address, value_ref_bytes) -> String

The ccall type a parameter's SIGNATURE is spelled from. A container C++ takes
by value and the thunk takes by address (`FunctionGen._stl_by_value`) is
spelled as a pointer, so it relaxes to `::Any` like one, whatever its own name
is bound to: the value such a container is returned as, a `Ref` and a `Ptr`
all pass (`_pointer_arg_type`). So is any other record the thunk takes by the
address of the caller's object (`object_address`, from
`FunctionGen.takes_object_address`: a `std::function` by value): spelled by
its own name, the position took only a value of the empty placeholder struct
that name is bound to, which is nothing a pointer conversion accepts. A
reference to a smart pointer (`value_ref_bytes`, from `_value_ref_bytes`) is
its typed pointer or a `Ref` of the bytes one is returned as. Any other
parameter keeps `ctype`. The function loop and the overload prediction both
spell a position through this.
"""
function _by_address_ctype(ctype::AbstractString, c_type::AbstractString; object_address::Bool = false,
                           value_ref_bytes::Int = 0, owned_value::Bool = false, owned_ref::Bool = false,
                           owned_class_ref::Bool = false, managed_ref::Union{Nothing,AbstractString} = nothing,
                           smart_forms::Vector{String} = String[])
    (object_address || JLCSIRGenerator.FunctionGen._stl_by_value(c_type)) && return "Ptr{Cvoid}"
    # A reference to a container the wrapper returns as its bytes and has only
    # a placeholder struct for (`_value_ref_bytes`): the typed pointer, or a
    # `Ref` of exactly those bytes. Where the wrapper returns one as the
    # object itself (`owned_ref`), that object and a `Ref` of it as well.
    if value_ref_bytes > 0
        bytes = "NTuple{$(value_ref_bytes), UInt8}"
        # ...or where one is made from the object it holds of another type
        # (`smart_forms`, `_conversion_target`).
        owned = owned_ref ? ", $(_OWNED){$bytes}, Base.RefValue{$(_OWNED){$bytes}}" : join(", " * f for f in smart_forms)
        return "Union{$(ctype), Base.RefValue{$bytes}$owned}"
    end
    # A library class taken by value that the wrapper returns as the object
    # itself (`owned_value`): the plain value, the object, or `move` of it.
    owned_value && return "Union{$(ctype), $(_OWNED){$(ctype)}, $(_MOVED){$(ctype)}}"
    # A reference to such a class (`owned_class_ref`): what `Ref{T}` takes,
    # the object, or a `Ref` of the object (how the plain value was passed).
    # A reference to a class made with `new` (`managed_ref`, its owning type):
    # the owning type too.
    m = match(r"^Ref\{([A-Za-z_][A-Za-z0-9_]*)\}$", String(ctype))
    held = (owned_class_ref && m !== nothing) ? ", $(_OWNED){$(m.captures[1])}, Base.RefValue{$(_OWNED){$(m.captures[1])}}" : ""
    made = (managed_ref !== nothing && m !== nothing) ? ", $(managed_ref)" : ""
    # A smart pointer to the class, held as an object (`smart_forms`,
    # `_smart_ref_forms`): the object it points at.
    smart = m === nothing ? "" : join(", " * f for f in smart_forms)
    isempty(held) && isempty(made) && isempty(smart) && return String(ctype)
    return "Union{$(ctype)$(held)$(made)$(smart)}"
end

const _OWNED = "RepliBuild.CxxObjects.Owned"
const _MOVED = "RepliBuild.CxxObjects.Moved"

"""
    _ownership_kind(c_type, own_types, structs, record_abi; ret) -> nothing | NamedTuple

What the build's compiler said about the C++ type a by-value parameter or
return (`ret`) crosses as: the metadata's `ownership` entry under
`FunctionGen.owned_key`, with the number of its three functions
(`replibuild_own_end_<id>`). `nothing` for a type that does not cross by value
through an address, and for metadata built before the question was asked: the
wrapper then does what it did.
"""
function _ownership_kind(c_type::AbstractString, own_types, structs, record_abi; ret::Bool = false)
    isempty(own_types) && return nothing
    key = JLCSIRGenerator.FunctionGen.owned_key(String(c_type), structs, record_abi; ret)
    key === nothing && return nothing
    facts = get(own_types, key, nothing)
    facts isa AbstractDict || return nothing
    return _kind_from_facts(key, facts)
end

# The kind the metadata's `ownership` entry `facts`, filed under `key`, describes.
# An entry that is another key's type spelled another way (`same_as`,
# `OwnershipUnit.merged`) is that key's kind, under that key's name: one type
# has one name in a wrapper, whichever spelling a signature gave it.
function _kind_from_facts(key::AbstractString, facts::AbstractDict)
    m = match(r"_(\d+)$", String(get(facts, "end_symbol", "")))
    m === nothing && return nothing
    key = String(get(facts, "same_as", key))
    # A smart pointer: the class the build's compiler said it points at, and
    # the function that reads the stored pointer (`OwnershipUnit.PTR_PREAMBLE`).
    p = get(facts, "pointee", nothing)
    pointee = (p isa AbstractDict && get(p, "type", nothing) isa AbstractString &&
               get(p, "symbol", nothing) isa AbstractString) ?
              (type = String(p["type"]), symbol = String(p["symbol"])) : nothing
    return (id = parse(Int, m.captures[1]), key = String(key),
            size = Int(get(facts, "size", 0)), align = Int(get(facts, "align", 0)),
            ends = get(facts, "ends", false) == true, copies = get(facts, "copy", false) == true,
            moves = get(facts, "move", false) == true,
            end_symbol = String(get(facts, "end_symbol", "")), copy_symbol = String(get(facts, "copy_symbol", "")),
            move_symbol = String(get(facts, "move_symbol", "")), pointee = pointee)
end

"""
    _std_function_facts(c_type, own_types, structs, record_abi) -> nothing | (key, facts)

The metadata's `ownership` entry for the `std::function` a C type names in any
position, and the key the type is known by. The entry is filed under the key
a by-value crossing has in this extraction, which is the type's own spelling
unless the build gave it a layout. A spelling that is another key's type
(`same_as`: a signature described from a demangled name writes
`std::function<int (int)>` where the DWARF writes `function<int (int)>`) is
known by that key, so one C++ type is one type in the wrapper.
"""
function _std_function_facts(c_type::AbstractString, own_types, structs, record_abi)
    isempty(own_types) && return nothing
    FG = JLCSIRGenerator.FunctionGen
    key = FG.std_function_key(String(c_type))
    key === nothing && return nothing
    for k in (FG.owned_key(key, structs, record_abi), FG.owned_key(key, structs, record_abi; ret = true), key)
        k === nothing && continue
        f = get(own_types, k, nothing)
        f isa AbstractDict || continue
        return (String(get(f, "same_as", k)), f)
    end
    return nothing
end

"""
    _std_function_plan(c_type, own_types, structs, record_abi) -> nothing | NamedTuple | String

What the build's compiler said about the `std::function` a parameter or return
of C type `c_type` names, in any position (`FunctionGen.std_function_key`): by
value, by reference, behind a pointer.

`nothing` when it names none, or the metadata has no `function` facts for it
(built before they were asked for, a graph library, a `function<…>` template
of the library's own, which the compiler said is not the standard one): the
wrapper then does what it did. A `NamedTuple` when a wrapper can make one from
a Julia function and call one (`CxxFunctions`): the ownership `kind`, the C
types the call returns and takes as wrapper text (`ret`, `args`, from
`CxxFunctions.c_type`), whether a made function can throw, and the two
functions' names. A `String` when the compiler described the call and the
wrapper does not carry it (a class by value that is no string, `long double`,
a convention this runtime does not serve): the reason,
which names the type and is written beside the call.
"""
function _std_function_plan(c_type::AbstractString, own_types, structs, record_abi)
    found = _std_function_facts(c_type, own_types, structs, record_abi)
    found === nothing && return nothing
    (key, facts) = found
    fn = get(facts, "function", nothing)
    fn isa AbstractDict || return nothing
    kind = _kind_from_facts(key, facts)
    (kind === nothing || kind.size <= 0 || kind.align > 16) && return nothing
    version = Int(get(fn, "version", 0))
    version in CxxFunctions.SERVED ||
        return "C++ `$key` is not made from a Julia function, nor called from Julia: the library was built by a " *
               "RepliBuild whose functions for it follow convention $version, and this one serves " *
               "$(first(CxxFunctions.SERVED)) to $(last(CxxFunctions.SERVED)). Run RepliBuild.build again"
    pair(x) = (Int(x[1]), Int(x[2]))
    ret = pair(get(fn, "ret", Any[0, 0]))
    args = Tuple{Int,Int}[pair(a) for a in get(fn, "args", Any[])]
    R = CxxFunctions.c_type(ret...)
    A = Union{Nothing,String}[CxxFunctions.c_type(a...) for a in args]
    bad = String[]
    R === nothing && push!(bad, "returns $(CxxFunctions.refusal(ret...))")
    for (i, a) in enumerate(A)
        a === nothing && push!(bad, "takes $(CxxFunctions.refusal(args[i]...)) as argument $i")
    end
    isempty(bad) ||
        return "C++ `$key` is not made from a Julia function, nor called from Julia: its call " * join(bad, " and ")
    return (key = key, kind = kind, ret = String(R), args = String[String(a) for a in A],
            throws = get(fn, "throws", false) == true, version = version,
            make_symbol = String(get(fn, "make_symbol", "")), call_symbol = String(get(fn, "call_symbol", "")))
end

"""
    _std_function_shared_names(plans, placeholders) -> Dict{String,Vector{String}}

The placeholder names more than one carried `std::function` type has in the
module, each with the types' C++ keys, sorted. A type's Julia name does not
say how an argument is taken (`_sanitize_cpp_type_name` drops `&` and `&&`),
so `function<void (T&)>` and `function<void (T&&)>` are one name. `P(f)` and
`(f::Ptr{P})(args...)` are one method each: with two types behind `P` neither
is theirs, and neither is defined (`_std_function_chunk`). A Julia function
still goes where either type is taken, and a returned one is held and called.
"""
function _std_function_shared_names(plans::AbstractDict, placeholders)
    by_name = Dict{String,Vector{String}}()
    for id in sort!(collect(keys(plans)))
        jn = _sanitize_cpp_type_name(plans[id].key)
        jn in placeholders && push!(get!(() -> String[], by_name, jn), String(plans[id].key))
    end
    return Dict{String,Vector{String}}(n => sort!(ks) for (n, ks) in by_name if length(ks) > 1)
end

"""
    _report_std_functions(plans, refusals, shared)

The wrap's line for `std::function`: how many types a Julia function is taken
for and can be called, each type the build described whose call the wrapper
does not carry, with why, and the types that share one name in the module
(`_std_function_shared_names`). Silent for a library with none of these.
"""
function _report_std_functions(plans::AbstractDict, refusals::AbstractDict, shared::AbstractDict = Dict{String,Vector{String}}())
    isempty(plans) ||
        println("  wrap: $(length(plans)) std::function type(s) are made from a Julia function and called from Julia: ",
                join(first(sort!(String[p.key for p in values(plans)]), 6), ", "), length(plans) > 6 ? ", …" : "")
    for name in sort!(collect(keys(shared)))
        println("  wrap: C++ ", join(("`$k`" for k in shared[name]), " and "), " have one name in this module (`$name`): ",
                "no `$name(f)` makes one and a `Ptr{$name}` is not called. A Julia function still goes where either ",
                "is taken, and one the library returns by value is held and called")
    end
    for key in sort!(collect(keys(refusals)))
        println("  wrap: ", refusals[key])
    end
    return
end

"The wrapper's constant for a `std::function` type (`_std_function_chunk` defines them)."
_function_const(kind) = "_RB_FN_$(kind.id)"

"""
    _std_function_strict(pointer_type, size) -> String

The Julia type a `std::function` parameter takes at a position an overload set
disagrees on: a Julia function, a pointer to the type (`pointer_type`, the
wrapper's typed pointer where the type has a placeholder struct), or the
object the wrapper holds one as, by its bytes' size. Anywhere else the
position is `::Any`, and anything callable passes.
"""
_std_function_strict(pointer_type::AbstractString, size::Integer) =
    "Union{Function, $(pointer_type), $(_OWNED){NTuple{$(size), UInt8}}, $(_MOVED){NTuple{$(size), UInt8}}, " *
    "Base.RefValue{$(_OWNED){NTuple{$(size), UInt8}}}}"

"""
    _std_function_chunk(plans, placeholders) -> String

What the wrapper defines per `std::function` type the build described (`plans`,
by kind id): the C function a made one calls (`_rb_fn_entry_<id>`, a plain
function taking the holder first: no closure is made a C function), the
function that answers its address at run time, the `CxxFunctions.Signature`
constant, and, where the type has a placeholder struct `P` (`placeholders`),
`P(f)`, which makes one from a Julia function, and call syntax on a `Ptr{P}`
the library returned; neither where two types share `P`
(`_std_function_shared_names`).
"""
function _std_function_chunk(plans::AbstractDict, placeholders)
    isempty(plans) && return ""
    shared = _std_function_shared_names(plans, placeholders)
    io = IOBuffer()
    println(io, "# =============================================================================")
    println(io, "# std::function: a Julia function where C++ takes one, and one called from Julia")
    println(io, "# =============================================================================")
    println(io, "# Per type: the C function a std::function made from a Julia function calls (it")
    println(io, "# takes what holds the Julia function first), and what the build's compiler said")
    println(io, "# its call takes and returns. Addresses are found when first used, never baked.")
    println(io)
    for id in sort!(collect(keys(plans)))
        p = plans[id]
        names = ["a$(i)" for i in eachindex(p.args)]
        # The C function's own types: text is lent as a pointer to its
        # characters and their count, and a text result is not returned but
        # handed to a sink, which comes in front of the arguments.
        text_ret = p.ret == CxxFunctions.TEXT
        c_ret = text_ret ? "Cvoid" : p.ret
        c_args = String[CxxFunctions.entry_type(t) for t in p.args]
        lead = vcat(["holder" => "Ptr{Cvoid}", "thrown" => "Ptr{Culonglong}"],
                    text_ret ? ["sink" => "Ptr{RepliBuild.CxxFunctions.TextSink}"] : Pair{String,String}[])
        params = join(vcat(["$(n)::$(t)" for (n, t) in lead], ["$(n)::$(t)" for (n, t) in zip(names, c_args)]), ", ")
        types = join(vcat(String[last(l) for l in lead], c_args), ", ")
        println(io, "# C++ `$(replace(p.key, r"[\r\n]" => " "))`")
        println(io, "function _rb_fn_entry_$(id)($(params))::$(c_ret)")
        println(io, "    return RepliBuild.CxxFunctions.callback(", join(vcat([p.ret], String[first(l) for l in lead], names), ", "), ")")
        println(io, "end")
        println(io, "_rb_fn_pointer_$(id)() = @cfunction(_rb_fn_entry_$(id), $(c_ret), ($(types),))")
        println(io, "const _RB_FN_$(id) = RepliBuild.CxxFunctions.Signature($(_ownership_const(p.kind)), $(p.version), ",
                "$(p.ret), ($(join(p.args, ", "))$(length(p.args) == 1 ? "," : "")), $(repr(p.make_symbol)), ",
                "$(repr(p.call_symbol)), $(p.throws), _rb_fn_pointer_$(id), LIBRARY_PATH)")
        jn = _sanitize_cpp_type_name(p.key)
        if haskey(shared, jn)
            # One method per dispatch signature: a name two types share
            # makes neither and calls neither.
            others = join(("`$(replace(k, r"[\r\n]" => " "))`" for k in shared[jn] if k != p.key), ", ")
            println(io, "# `$(jn)` is also the name of C++ $(others) in this module: no `$(jn)(f)` makes this type,")
            println(io, "# and a `Ptr{$(jn)}` is not called. A Julia function goes where the type is taken.")
        elseif jn in placeholders
            sig = "(" * join(map(CxxFunctions.shown_type, p.args), ", ") * ") -> " * CxxFunctions.shown_type(p.ret)
            println(io, "\"\"\"")
            println(io, "    $(jn)(f)")
            println(io)
            println(io, "A C++ `$(replace(p.key, r"[\r\n]" => " "))` that calls the Julia function `f` as `$(sig)`, held by Julia: pass it")
            println(io, "wherever the type is taken, or call it. `f` stays alive for as long as this object or any")
            println(io, "copy C++ made of it does.")
            println(io, "\"\"\"")
            println(io, "$(jn)(f) = RepliBuild.CxxFunctions.make(NTuple{$(p.kind.size), UInt8}, _RB_FN_$(id), f)")
            println(io, "(f::Ptr{$(jn)})(args...) = RepliBuild.CxxFunctions.call(_RB_FN_$(id), Ptr{Cvoid}(f), nothing, args...)")
        end
        println(io)
    end
    return String(take!(io))
end

"The wrapper's constant for an ownership kind (`_ownership_kind_chunk` defines the ones its text names)."
_ownership_const(kind) = "_RB_OWN_$(kind.id)"

"""
    _ownership_kind_chunk(text, kinds) -> String

One `const _RB_OWN_<id> = RepliBuild.CxxObjects.Kind(…)` per kind the FINAL
text names, in id order: derived from the text, like the thunk slots, so a
chunk the dedup dropped leaves no constant and a call site never names one
that is not defined.
"""
function _ownership_kind_chunk(text::AbstractString, kinds::AbstractDict)
    ids = sort!(unique(Int[parse(Int, m.captures[1]) for m in eachmatch(r"\b_RB_OWN_(\d+)\b", text)]))
    isempty(ids) && return ""
    io = IOBuffer()
    println(io, "# What the build's compiler said about each C++ type this wrapper holds where C++")
    println(io, "# built it, or passes by value: its size, whether it is ended, copied and moved, and")
    println(io, "# the three functions the build compiled for it (found in the library at first use).")
    for id in ids
        haskey(kinds, id) || Base.error("internal error: the wrapper names _RB_OWN_$id and no kind was recorded for it")
        k = kinds[id]
        println(io, "const _RB_OWN_$id = RepliBuild.CxxObjects.Kind($(repr(k.key)), $(k.size), $(k.align), ",
                "$(k.ends), $(k.copies), $(k.moves), $(repr(k.end_symbol)), $(repr(k.copy_symbol)), $(repr(k.move_symbol)))")
    end
    println(io)
    return String(take!(io))
end

"""
    _pointee_chunk(text, kinds, struct_of) -> String

One `RepliBuild.CxxObjects.points_at!(_RB_OWN_<id>, …)` line per smart pointer
kind the text names (`kinds[id].pointee`, what the build's compiler said it
points at), in id order: the class's C++ name, the function that reads the
stored pointer, and, where `struct_of(name)` finds this module's struct for
the class, that struct and the structs of the bases it begins with. Written
after the structs, which it names; a held smart pointer then passes where
C++ takes that class (`CxxObjects._position_address`).
"""
function _pointee_chunk(text::AbstractString, kinds::AbstractDict, struct_of)
    ids = sort!(unique(Int[parse(Int, m.captures[1]) for m in eachmatch(r"\b_RB_OWN_(\d+)\b", text)]))
    io = IOBuffer()
    for id in ids
        k = get(kinds, id, nothing)
        (k === nothing || !hasproperty(k, :pointee) || k.pointee === nothing) && continue
        found = struct_of(k.pointee.type)
        print(io, "RepliBuild.CxxObjects.points_at!(_RB_OWN_$id, $(repr(k.pointee.type)), $(repr(k.pointee.symbol))")
        found === nothing ||
            print(io, ", ", found[1], ", (", join(found[2], ", "), length(found[2]) == 1 ? "," : "", ")")
        println(io, ")")
    end
    body = String(take!(io))
    isempty(body) && return ""
    return "# What each smart pointer this wrapper holds points at, as the build's compiler said: a held one\n" *
           "# passes where C++ takes that class, and `RepliBuild.pointee(x)` is the object's address.\n" *
           body * "\n"
end

"""
    _owned_return_doc(doc, owned_type) -> String

`doc`, a function's docstring, saying that it returns `owned_type`, the C++
object held where C++ built it, in the signature line and under `# Returns`.
"""
function _owned_return_doc(doc::AbstractString, owned_type::AbstractString)
    isempty(doc) && return String(doc)
    out = replace(String(doc), r"(\) -> )[^\n]*" => SubstitutionString("\\1" * escape_string(owned_type)); count = 1)
    return replace(out, r"(# Returns\n\s*- )`[^\n]*" =>
        SubstitutionString("\\1`" * escape_string(owned_type) * "`: the C++ object, held where C++ built it. Its destructor " *
                           "runs when Julia collects it, or at `RepliBuild.release!(x)`."); count = 1)
end

"""
    _value_ref_bytes(ctype, c_type, placeholders, record_abi) -> Int

The size of the bytes whose `Ref` also passes at a parameter, or 0 for a
parameter that takes no such thing. Nonzero for a REFERENCE (`ctype` is
`Ref{P}`) to a container the wrapper returns by value as its bytes
(`FunctionGen.stl_value_bytes`) and has only a placeholder struct for (`P in
placeholders`, the module's `struct P end`): a `std::shared_ptr`, a
`std::unique_ptr`.

No value of a placeholder exists, so `Ref{P}` took only a pointer already
typed `P`. `sp_read(Ref(sp_make(5)))`, the manual's way for a returned
container, was a `MethodError` (the type matrix, 2026-11-23), where a
reference to a `std::vector` took it. The position is not `::Any`: an untyped
pointer is anything, and a `@cfunction` pointer passed for a `std::function`
would be read as the object.
"""
function _value_ref_bytes(ctype::AbstractString, c_type::AbstractString, placeholders, record_abi)::Int
    m = match(r"^Ref\{([A-Za-z_][A-Za-z0-9_]*)\}$", String(ctype))
    (m !== nothing && String(m.captures[1]) in placeholders) || return 0
    FG = JLCSIRGenerator.FunctionGen
    t = FG._strip_top_cv(String(strip(c_type)))
    t = endswith(t, "&&") ? chop(t; tail = 2) : endswith(t, "&") ? chop(t) : return 0
    return FG.stl_value_bytes(FG._strip_top_cv(t), record_abi)
end

"""
    _pointer_arg_type(ctype, c_type; resolves) -> Union{String,Nothing}

What a Tier 2 body tells `JITManager.pointer_arg` a parameter is, or `nothing`
for a parameter that takes a value. `ctype` is the parameter's ccall type
(`_ccall_param_type`), `c_type` its C spelling, and `resolves(name)` whether a
Julia type name is bound in the wrapper. One derivation for every pointer
position, `this` included:

  * a container C++ takes by value and the thunk by address
    (`FunctionGen._stl_by_value`): `ByValue{NTuple{N, UInt8}}`, the bytes the
    wrapper returns one as;
  * any other record C++ takes by value through the address of the caller's
    object, with no layout here (`object_address`, from
    `FunctionGen.takes_object_address`: a `std::function`): its name, as
    the last case below;
  * a function pointer: `Ptr{Code}`;
  * a pointer to plain `char`: `Cstring`, or `CharBuffer` when the `char` is
    not `const` (`_points_to_writable_char`: the function may write into it,
    so a Julia string is refused there). Any other byte pointer (`unsigned
    char*`, `int8_t*`) and a reference to a `char` are data: `Ptr{UInt8}`,
    `Ptr{Int8}`;
  * `void*`, and a pointer to a scalar Julia has no type for (`long double&`,
    which the metadata spells `Ptr{Cvoid}`: the address of a caller's
    buffer): `Ptr{Cvoid}`;
  * a pointer or reference to a type the wrapper binds: `Ptr{T}`;
  * a pointer or reference to anything else (an STL container, a class only
    declared): `Ptr{Declared{…}}`, which carries the C++ type's name, so an
    object of a class that is certainly another one is refused
    (`_declared_pointer`); `Ptr{Opaque}` where there is no name to give.
"""
function _pointer_arg_type(ctype::AbstractString, c_type::AbstractString; resolves = _ -> true,
                           record_abi = Dict{String,Any}(), object_address::Bool = false)
    FG = JLCSIRGenerator.FunctionGen
    jm = "RepliBuild.JITManager"
    c = String(strip(c_type))
    # The bytes are the ones a by-value return of the same container gives
    # (`stl_value_bytes`): a value passes where its own type is named.
    FG._stl_by_value(c) &&
        return "$jm.ByValue{NTuple{$(FG.stl_value_bytes(c, record_abi)), UInt8}}"
    # A record C++ takes by value through the address of the caller's object,
    # and that the wrapper has no value of (`FunctionGen.takes_object_address`).
    object_address && return _declared_pointer(FG._strip_top_cv(c))
    # A `char*` whose `char` is not `const` may be written: a buffer, never a
    # Julia string (`JITManager.CharBuffer`).
    _points_to_writable_char(c) && (ctype == "Cstring" || occursin(r"^(?:Ptr|Ref)\{(?:UInt8|Int8|Cchar)\}$", ctype)) &&
        return "$jm.CharBuffer"
    ctype == "Cstring" && return "Cstring"
    m = match(r"^(?:Ptr|Ref)\{(.+)\}$", ctype)
    m === nothing && return nothing
    inner = String(m.captures[1])
    (startswith(c, "function_ptr") || occursin("(*", c)) && inner == "Cvoid" && return "Ptr{$jm.Code}"
    # What the C spelling points at: one declarator off, cv-qualifiers off.
    t = FG._strip_top_cv(c)
    is_pointer = endswith(t, "*")
    pointee = endswith(t, "&&") ? FG._strip_top_cv(chop(t; tail = 2)) :
              (is_pointer || endswith(t, "&")) ? FG._strip_top_cv(chop(t)) : ""
    inner in ("UInt8", "Int8", "Cchar", "Cuchar") &&
        return _points_to_plain_char(c) ? "Cstring" : "Ptr{$inner}"
    if inner == "Cvoid"
        pointee == "void" && return "Ptr{Cvoid}"
        mapped = JLCSIRGenerator.TypeUtils.map_cpp_type(pointee)
        scalar = !isempty(pointee) && mapped != "" && mapped != "!llvm.ptr" && !startswith(mapped, "!llvm.struct<\"")
        return scalar ? "Ptr{Cvoid}" : _declared_pointer(pointee)
    end
    names = (String(tok.match) for tok in eachmatch(r"[A-Za-z_][A-Za-z0-9_]*", inner))
    return all(resolves, names) ? "Ptr{$inner}" : _declared_pointer(pointee)
end

"""
    _declared_pointer(name) -> String

What a body tells `JITManager.pointer_arg` a pointer to an object of the C++
type `name` is, where the wrapper has no Julia type for it:
`Ptr{JITManager.Declared{:var"<name>"}}`. `Ptr{JITManager.Opaque}` for a type
with no name of its own a caller could hold an object of: a pointer to a
pointer, a lambda or another unnamed type (whose spelling is a file's path), a
spelling the metadata does not have.
"""
function _declared_pointer(name::AbstractString)::String
    jm = "RepliBuild.JITManager"
    n = String(strip(name))
    (isempty(n) || n in ("void", "unknown", "?") || endswith(n, "*") || endswith(n, "&") || endswith(n, "]") ||
     occursin(r"lambda|unnamed|anonymous|\(\*|[\"\\\\/\$'\n]", n)) && return "Ptr{$jm.Opaque}"
    return "Ptr{$jm.Declared{:var\"$n\"}}"
end

"""
    _class_table_chunk(classes) -> String

What each class of the module is to C++ (`CxxClasses.Class`): a constant and
one line per class, from `(struct, C++ name, bases, unnamed, known)`, where
`bases` lists `(struct, where, helper)` and `unnamed` `(C++ name, where)`, as
the final text defines the structs. Written after every type. `""` for none.
"""
function _class_table_chunk(classes)::String
    isempty(classes) && return ""
    at(w) = w isa Integer ? string(w) : repr(w::Symbol)
    io = IOBuffer()
    println(io, "# What each class is to C++: its name, where its bases are in an object, and the bases this")
    println(io, "# module has no struct for. An object of another class is refused where C++ takes one")
    println(io, "# (`RepliBuild.CxxClasses`).")
    println(io, "const _RB_CLASSES = RepliBuild.CxxClasses.Classes()")
    for (jn, name, bases, unnamed, known) in classes
        print(io, "RepliBuild.CxxClasses.class!(_RB_CLASSES, $jn, $(repr(name))")
        isempty(bases) || print(io, "; bases = (", join(("($b, $(at(w))" * (isempty(h) ? "" : ", $(repr(h))") * ")" for (b, w, h) in bases), ", "), ",)")
        isempty(unnamed) || print(io, isempty(bases) ? "; " : ", ", "unnamed = (",
                                  join(("($(repr(b)), $(at(w)))" for (b, w) in unnamed), ", "), ",)")
        known || print(io, isempty(bases) && isempty(unnamed) ? "; " : ", ", "known = false")
        println(io, ")")
    end
    println(io)
    return String(take!(io))
end

"""
    _pointer_vector_types(P) -> nothing | :any | Vector{String}

The Julia vectors a pointer position takes as the memory it points at, from
what a body converts it with (`_pointer_arg_type`, `JITManager.pointer_arg`):
`:any` for a `void*` and for a pointer to pointers (`char**` takes a vector of
strings on a plain call); the element types otherwise, bytes of either sign for
a `char*`, `T` for a `T*`; `nothing` for a position that takes none.
"""
function _pointer_vector_types(P)
    P === nothing && return nothing
    p = String(P)
    p == "Ptr{Cvoid}" && return :any
    (p in ("Cstring", "Ptr{UInt8}", "Ptr{Int8}") || endswith(p, ".CharBuffer")) && return ["UInt8", "Int8"]
    m = match(r"^Ptr\{(.+)\}$", p)
    (m === nothing || occursin("JITManager.", p)) && return nothing
    startswith(m.captures[1], "Ptr{") && return :any
    return [_concrete_sig_type(String(m.captures[1]))]
end

"""
    _type_name_bound(t, defined_names) -> Bool

Whether a parameter annotation `t` resolves when the wrapper is included: a
composed type (`Ref{ImVec2}`, `NTuple{4, UInt8}`, a `Union`) resolves through
its parts; a bare name must be a record this module emits or a name bound in
`Base`/`Core`. An emitted enum is NOT bound here on purpose: an enum parameter
relaxes to `::Any` like a pointer unless an overload set disagrees on it
(`_strict_param_spelling`), so a caller may keep passing an `Integer`.
"""
function _type_name_bound(t::AbstractString, defined_names)::Bool
    occursin(r"[{}<>,\s\.]", t) && return true
    t in defined_names && return true
    sym = Symbol(t)
    return isdefined(Base, sym) || isdefined(Core, sym)
end

"The `::Any`-relaxed kind a parameter's C type takes in a signature the loop builds."
_relaxed_param_kind(t::AbstractString, bound) =
    t in _INTEGER_CTYPES ? "Integer" :
    (startswith(t, "Ptr{") || !bound(t)) ? "Any" : String(t)

const _CHAR_POINTER_CTYPES = ("Ptr{UInt8}", "Ptr{Int8}", "Ptr{Cchar}", "Ptr{Cuchar}", "Cstring")
const _CHAR_POINTER_UNION = "Union{AbstractString, Cstring, Ptr{UInt8}, Ptr{Int8}, AbstractVector{UInt8}}"

"""
    _strict_param_spelling(t; bound, owners, is_enum) -> String

The dispatch-relevant Julia type a parameter of C type `t` takes at a position
an overload set disagrees on: what tells the overloads apart while admitting
what callers pass today through `::Any`.

  * an integer: its C type (`Cint`, `Clonglong`), as before;
  * `Ptr{Cvoid}`: `Any`, the catch-all the `void*` overload always was;
  * a `char*` of either sign, or `Cstring`: a `String`, a `Cstring`, a byte
    pointer or a byte vector (`_CHAR_POINTER_UNION`), which is what
    `JITManager.invoke` and `ccall` convert;
  * `Ptr{T}` for a `T` this module emits (or an enum): `Ptr{T}`, `Ref{T}`, an
    `AbstractVector{T}`, and the owning types that `unsafe_convert` to
    `Ptr{T}` (`Managed<T>`, a factory struct; `owners(T)`), so a `Managed`
    object still passes where it did;
  * `Ptr{T}` for a `T` nothing emits: `Any` (the name would not resolve);
  * an emitted enum: the enum type itself, never `Integer`: beside an integer
    overload, `Union{E, Integer}` would take the integers meant for it;
  * anything else: `t` as the loop already spells it.

`derived(T)` names the emitted classes that begin with `T` (a chain of
non-virtual bases at offset 0, `_primary_bases`), whose objects are a `T`
at the same address; each adds its own `Ptr`, `Ref`, `AbstractVector` and
owning types. A member's receiver is spelled with it
(`_receiver_collision_groups`): the object of a derived class reaches its
base's member there as it reaches it at `::Any`. A pointer parameter is
spelled without it, as it always was.

A reference to a class other classes derive from (`Ref{T}`, or the union a
held class's reference is spelled with, `_by_address_ctype`) is spelled with
`derived(T)` too, there the classes deriving from `T` at a static offset
(`_ancestor_offsets`): what the position took, `T`'s owning types, and per
derived class its `Ref` (a typed pointer is one) and its owning types, each
held object with its `Ref` as well. `JITManager.pointer_arg(ClassRef{T}, x)`
moves the address to the `T` part (`_class_ref_name`). With no `derived(T)`
a reference is spelled as it always was.

The overload prediction (`_integer_width_overloads`) and the function loop
both spell a strict position through this, so they agree by construction.
"""
function _strict_param_spelling(t::AbstractString; bound = _ -> true, owners = _ -> String[],
                                is_enum = _ -> false, derived = _ -> String[])::String
    t = String(t)
    t in _INTEGER_CTYPES && return t
    t == "Ptr{Cvoid}" && return "Any"
    t in _CHAR_POINTER_CTYPES && return _CHAR_POINTER_UNION
    m = match(r"^Ptr\{(.+)\}$", t)
    if m !== nothing
        inner = String(m.captures[1])
        (bound(inner) || is_enum(inner)) || return "Any"
        parts = ["Ptr{$inner}", "Ref{$inner}", "AbstractVector{$inner}"]
        append!(parts, owners(inner))
        for d in derived(inner)
            bound(d) || continue
            append!(parts, ["Ptr{$d}", "Ref{$d}", "AbstractVector{$d}"])
            append!(parts, owners(d))
        end
        return "Union{" * join(unique(parts), ", ") * "}"
    end
    r = _class_ref_parts(t)
    if r !== nothing
        (inner, took) = r
        ds = String[d for d in derived(inner) if bound(d)]
        if !isempty(ds)
            parts = copy(took)
            _held_forms!(parts, owners(inner))
            for d in ds
                push!(parts, "Ref{$d}")
                _held_forms!(parts, owners(d))
            end
            return "Union{" * join(unique(parts), ", ") * "}"
        end
    end
    is_enum(t) && return t
    bound(t) || return "Any"
    return t
end

# Owning types as a position spells them, each held object (`Owned{X}`) with
# the `Ref` of it a returned object used to be passed as.
function _held_forms!(parts::Vector{String}, owned)
    for o in owned
        push!(parts, o)
        startswith(o, _OWNED * "{") && push!(parts, "Base.RefValue{$o}")
    end
    return parts
end

"""
    _class_ref_parts(t) -> nothing | (class, parts)

For a reference position's spelling `t`, `Ref{T}` or the `Union` whose first
member is `Ref{T}` (`_by_address_ctype`), the class `T` and the members of
`t`. `nothing` for anything else.
"""
function _class_ref_parts(t::AbstractString)
    s = String(t)
    m = match(r"^Ref\{([A-Za-z_][A-Za-z0-9_]*)\}$", s)
    m === nothing || return (String(m.captures[1]), [s])
    (startswith(s, "Union{Ref{") && endswith(s, "}")) || return nothing
    parts = String[strip(p) for p in _split_toplevel_commas(s[ncodeunits("Union{")+1:prevind(s, lastindex(s))])]
    m = match(r"^Ref\{([A-Za-z_][A-Za-z0-9_]*)\}$", first(parts))
    m === nothing && return nothing
    return (String(m.captures[1]), parts)
end

"""
    _class_ref_name(c_type, ct) -> nothing | String

The class a parameter of C spelling `c_type` and ccall type `ct` refers to
when it is a reference to a class: `T&` or `const T&` (never `T&&`, which a
caller gives up) whose ccall type is `Ref{T}`. The function loop and the
overload prediction ask the generator's `_class_ref_at`, which adds that
other classes derive from `T` (`_ancestor_offsets`) and that no sibling
overload takes a pointer to one of them at the position
(`_class_ref_overlaps`).
"""
function _class_ref_name(c_type::AbstractString, ct::AbstractString)
    m = match(r"^Ref\{([A-Za-z_][A-Za-z0-9_]*)\}$", String(ct))
    m === nothing && return nothing
    t = replace(String(strip(String(c_type))), r"\s+" => " ")
    (endswith(t, "&") && !endswith(t, "&&")) || return nothing
    return String(m.captures[1])
end

"""
    _ancestor_offsets(key, bases_of) -> Dict{String,Any}

Every base class of the class `key`, at any depth, with where its part is in
an object of `key`: an `Int`, the sum of the static offsets on the way (0 for
a base it begins with), `:virtual` where the way passes a virtual base (the
offset is the object's own, read from its vtable), or `:ambiguous` where two
ways give two places (C++ refuses that conversion). `bases_of(k)` lists `k`'s
direct bases as `(key, is_virtual, offset)`.
"""
function _ancestor_offsets(key::AbstractString, bases_of)::Dict{String,Any}
    out = Dict{String,Any}()
    note!(b, v) = begin
        old = get(out, b, nothing)
        if old === nothing
            out[b] = v
        elseif old != v
            # Reached twice: one virtual base is one part, two places are two.
            out[b] = (old === :virtual && v === :virtual) ? :virtual : :ambiguous
        end
    end
    walk(k, at, depth) = begin
        depth > 64 && return
        for (b, virt, off) in bases_of(k)
            v = (virt || at === :virtual) ? :virtual : at + off
            note!(b, v)
            walk(b, v, depth + 1)
        end
    end
    walk(String(key), 0, 0)
    return out
end

"""
    _class_ref_overlaps(functions, ccall_param_type, class_of, related) -> Dict{String,Set{Int}}

For each mangled symbol, the positions in `func["parameters"]` where it takes
a reference to a class (`class_of(c_type, ct)`) and another function of the
same Julia name and as many parameters takes there a POINTER to that class
or to a class derived from it (`related(T)`). Such a reference keeps the
spelling it had (`Ref{T}`): spelled as a reference that takes derived
objects, its union and the pointer's would both hold `Ref{T}` and neither
would be more specific, so a call with either would be ambiguous where it
went to the reference before. Grouped as `_text_overload_positions` groups.
"""
function _class_ref_overlaps(functions, ccall_param_type, class_of, related)
    groups = Dict{Tuple{String,Int},Vector{Tuple{String,Int,Vector{Any}}}}()
    for func in functions
        get(func, "is_vararg", false) == true && continue
        raw = get(func, "parameters", Any[])
        func_name = String(get(func, "name", ""))
        mangled = String(get(func, "mangled", func_name))
        class_name = String(get(func, "class", ""))
        jname = get(func, "is_method", false) == true && !isempty(class_name) ? "$(class_name)_$(func_name)" : func_name
        jname = _julia_function_name(jname, mangled)
        skip = (!isempty(raw) && get(raw[1], "name", "") == "this") ? 1 : 0
        what = Any[]
        for p in raw[skip+1:end]
            c = String(get(p, "c_type", ""))
            ct = ccall_param_type(String(get(p, "julia_type", "Any")), c)
            n = class_of(c, ct)
            mp = match(r"^Ptr\{([A-Za-z_][A-Za-z0-9_]*)\}$", ct)
            push!(what, n !== nothing ? (:ref, n) : mp !== nothing ? (:ptr, String(mp.captures[1])) : nothing)
        end
        push!(get!(() -> Tuple{String,Int,Vector{Any}}[], groups, (jname, length(what))), (mangled, skip, what))
    end
    out = Dict{String,Set{Int}}()
    for key in sort!(collect(keys(groups)))
        members = groups[key]
        length(unique(first.(members))) >= 2 || continue
        for j in 1:key[2], (mangled, skip, what) in members
            w = what[j]
            (w isa Tuple && w[1] === :ref) || continue
            rel = related(w[2])
            any(m -> m[1] != mangled && m[3][j] isa Tuple && m[3][j][1] === :ptr && m[3][j][2] in rel, members) &&
                push!(get!(() -> Set{Int}(), out, mangled), j + skip)
        end
    end
    return out
end

"""
    _object_param_spelling(sig_c_type, strict, is_receiver, class_ref; bound, owners, is_enum, derived, ref_derived) -> String

A pointer, reference or receiver position's type in a signature the function
loop writes. Relaxed (no overload set disagrees on it): `_relaxed_param_kind`,
and `Any` for a reference to a class others derive from (`class_ref`, the
class), which `JITManager.pointer_arg(ClassRef{T}, x)` checks. Strict:
`_strict_param_spelling`, with the classes that begin with the receiver's
class for a receiver (`derived`) and the classes deriving from the class at a
static offset for such a reference (`ref_derived`). The overload prediction
spells the reference through `_strict_param_spelling` with the same
`ref_derived`.
"""
function _object_param_spelling(sig_c_type::AbstractString, strict::Bool, is_receiver::Bool, class_ref;
                                bound, owners, is_enum, derived, ref_derived)::String
    strict || return class_ref !== nothing ? "Any" : _relaxed_param_kind(sig_c_type, bound)
    return _strict_param_spelling(sig_c_type; bound, owners, is_enum,
                                  derived = is_receiver ? derived : class_ref !== nothing ? ref_derived : (_ -> String[]))
end

"""
    _base_offset_chunk(text, index) -> String

One `RepliBuild.JITManager.base_offset(::Type{B}, ::Type{D}) = …` line per
class `D` deriving from a class `B` the FINAL text names at a reference
position (`JITManager.ClassRef{B}`) or in an upcast helper
(`JITManager.object_address(B, …)`): `index(B)` lists `(D, where)` with
`where` an offset, `(:virtual, helper)` or `(:ambiguous, helper)`. In sorted
order, after the types it names. Derived from the text, so a chunk the dedup
dropped names nothing here.
"""
function _base_offset_chunk(text::AbstractString, index)
    named = Set{String}()
    for m in eachmatch(r"JITManager\.ClassRef\{([A-Za-z_][A-Za-z0-9_]*)\}", text)
        push!(named, String(m.captures[1]))
    end
    for m in eachmatch(r"JITManager\.object_address\(([A-Za-z_][A-Za-z0-9_]*),", text)
        push!(named, String(m.captures[1]))
    end
    io = IOBuffer()
    for b in sort!(collect(named))
        for (d, at) in index(b)
            print(io, "RepliBuild.JITManager.base_offset(::Type{$b}, ::Type{$d}) = ")
            println(io, at isa Integer ? string(at) :
                        "RepliBuild.JITManager.NotStatic(:$(at[1]), $(repr(Symbol(at[2]))))")
        end
    end
    body = String(take!(io))
    isempty(body) && return ""
    return "# Where each class's part is in an object of a class derived from it: a reference to the class\n" *
           "# takes such an object at that part (`RepliBuild.JITManager.ClassRef`).\n" * body * "\n"
end

"""
    _overload_receiver(func, struct_types) -> (jname, listed, injected)

How the function loop names `func` and whether it takes a receiver: `listed`
when the metadata's first parameter is `this`, `injected` when the loop puts
one in front (a member whose definition did not say it is static, of a class
`_cpp_this_param` knows, or one whose definition says it has a receiver). The
overload questions ask this, so they see the receivers the loop writes.

With `name = false` the name is `""` and `_julia_function_name` is not asked:
it records each operator's old name for the run (`_OPERATOR_LEGACY`), which
a caller after `_operator_legacy_aliases` must not fill again.
"""
function _overload_receiver(func, struct_types; name::Bool = true)
    raw = get(func, "parameters", Any[])
    func_name = String(get(func, "name", ""))
    mangled = String(get(func, "mangled", func_name))
    class_name = String(get(func, "class", ""))
    is_method = get(func, "is_method", false) == true
    hop = get(func, "has_object_pointer", nothing)
    jname = !name ? "" :
            _julia_function_name(is_method && !isempty(class_name) ? "$(class_name)_$(func_name)" : func_name, mangled)
    listed = !isempty(raw) && get(raw[1], "name", "") == "this"
    injected = is_method && !isempty(class_name) && hop !== false && !listed &&
               (_cpp_this_param(class_name, func_name, struct_types) !== nothing || hop === true)
    return (jname, listed, injected)
end

"""
    _injected_receiver(func, struct_types) -> Union{Dict,Nothing}

The `this` parameter the function loop puts in front of a member whose
metadata lists none (`_overload_receiver`'s `injected`): the class's typed
pointer where `_cpp_this_param` knows the class, else, when the definition
says there is a receiver, an untyped one (`Ptr{Cvoid}`, the same width).
`nothing` where the loop injects nothing. The loop and the overload
prediction both take it from here.
"""
function _injected_receiver(func, struct_types; params = get(func, "parameters", Any[]))
    class_name = String(get(func, "class", ""))
    func_name = String(get(func, "name", ""))
    hop = get(func, "has_object_pointer", nothing)
    (get(func, "is_method", false) == true && !isempty(class_name) && hop !== false) || return nothing
    (!isempty(params) && get(params[1], "name", "") == "this") && return nothing
    this_param = _cpp_this_param(class_name, func_name, struct_types)
    if this_param === nothing && hop === true
        # The definition DIE says there is a receiver, and the class has no
        # emitted Julia type. `Ptr{Cvoid}` is the same width; leaving it off
        # would disagree with the thunk.
        this_param = Dict{String,Any}(
            "name" => "this",
            "c_type" => String(class_name) * "*",
            "julia_type" => "Ptr{Cvoid}",
            "position" => 0,
            "is_synthesized" => true,
        )
    end
    return this_param
end

"""
    _receiver_class(func) -> String

The class a member function's receiver is an object of, as
`_crossing_identities` reads it: the demangler's `class`, with `const`,
`volatile` and spaces cut. Two members of one name are members of
different classes when these differ.
"""
_receiver_class(func) =
    replace(replace(String(get(func, "class", "")), r"\b(?:const|volatile)\b" => ""), r"\s+" => "")

"""
    _receiver_overload_positions(functions, struct_types) -> Dict{String,Set{Int}}

For each mangled symbol of a function with no receiver, the positions in
`func["parameters"]` where another function of the same Julia name and as
many arguments (a receiver counted) takes its receiver: position 1, where a
member function's object goes and a static or free function's first
argument. Only functions with no receiver have such a position.

An untyped pointer (`Ptr{Cvoid}`) is how a caller holds an object it made
(`Libc.malloc` and the constructor, a pointer a library function returned),
and a receiver is `::Any`, so it takes one. A parameter spelled to take an
untyped pointer as well (a `std::string`'s address, `_STD_STRING_PARAM`; an
array's or a `std::function`'s strict spelling where the type has no typed
pointer) is more specific than `::Any`, so Julia gave it the object: POCO's
`RegularExpression::match(subject, offset)` called the static
`match(subject, pattern, options)` with the object read as a `std::string`
(2026-12-11). At such a position the parameter takes no untyped pointer
(`_untyped_pointer_dropped`), and the object goes to the member, as in C++.
The overload prediction and the function loop both spell the position so.
"""
function _receiver_overload_positions(functions, struct_types)::Dict{String,Set{Int}}
    # (name, arguments with a receiver counted) => (symbol, has a receiver, parameter count)
    groups = Dict{Tuple{String,Int},Vector{Tuple{String,Bool,Int}}}()
    for func in functions
        get(func, "is_vararg", false) == true && continue
        (jname, listed, injected) = _overload_receiver(func, struct_types)
        n = length(get(func, "parameters", Any[]))
        push!(get!(() -> Tuple{String,Bool,Int}[], groups, (jname, n + (injected ? 1 : 0))),
              (String(get(func, "mangled", "")), listed || injected, n))
    end
    out = Dict{String,Set{Int}}()
    for key in sort!(collect(keys(groups)))
        members = groups[key]
        length(unique(first.(members))) >= 2 || continue
        any(m -> m[2], members) || continue
        for (mangled, receiver, n) in members
            (receiver || n < 1) && continue
            push!(get!(() -> Set{Int}(), out, mangled), 1)
        end
    end
    return out
end

"""
    _untyped_pointer_dropped(spelled) -> String

`spelled` without `Ptr{Cvoid}` among the types of its `Union`: what a
position facing another overload's receiver takes
(`_receiver_overload_positions`). Anything else is returned as it is.
"""
function _untyped_pointer_dropped(spelled::AbstractString)::String
    s = String(spelled)
    (startswith(s, "Union{") && endswith(s, "}")) || return s
    parts = String[strip(p) for p in _split_toplevel_commas(s[ncodeunits("Union{")+1:prevind(s, lastindex(s))])]
    kept = filter(p -> !(p in ("Ptr{Cvoid}", "Ptr{Nothing}")), parts)
    (length(kept) == length(parts) || isempty(kept)) && return s
    return "Union{" * join(kept, ", ") * "}"
end

"""
    _demangled_param_types(demangled) -> Union{Nothing,Vector{String}}

The parameter types of a demangled function name, as the demangler spells
them: the last parenthesized group, after any trailing `const`, `volatile`,
`&`, `&&` or `noexcept`, split at its depth-0 commas (`<>`, `()`, `[]` and
`{}` nest). `(void)` is no parameters. `nothing` where the name does not end
in a parameter list.
"""
function _demangled_param_types(demangled::AbstractString)
    s = String(strip(demangled))
    while true
        m = match(r"\s*(?:\bconst|\bvolatile|&&|&|\bnoexcept)$", s)
        (m === nothing || m.offset <= 1) && break
        s = String(rstrip(SubString(s, 1, prevind(s, m.offset))))
    end
    endswith(s, ")") || return nothing
    depth = 0
    open = 0
    i = lastindex(s)
    while i >= firstindex(s)
        c = s[i]
        if c == ')'
            depth += 1
        elseif c == '('
            depth -= 1
            depth == 0 && (open = i; break)
        end
        i = prevind(s, i)
    end
    open == 0 && return nothing
    inner = strip(SubString(s, nextind(s, open), prevind(s, lastindex(s))))
    (isempty(inner) || inner == "void") && return String[]
    out = String[]
    depth = 0
    start = firstindex(inner)
    for j in eachindex(inner)
        c = inner[j]
        if c in ('<', '(', '[', '{')
            depth += 1
        elseif c in ('>', ')', ']', '}')
            depth = max(0, depth - 1)
        elseif c == ',' && depth == 0
            push!(out, String(strip(SubString(inner, start, prevind(inner, j)))))
            start = nextind(inner, j)
        end
    end
    push!(out, String(strip(SubString(inner, start))))
    return out
end

"""
    _crossing_identities(functions, struct_types, ccall_param_type; concrete) -> Dict{String,Vector{Tuple{Bool,String}}}

Per mangled symbol, what the function reads each argument as, receiver
first where the loop writes one: `(is_receiver, type)`. A receiver is its
class; an integer is the Julia type its width is on this host (`concrete`),
so `int` and `long` on LLP64 are one; a pointer to `char` of either sign is
`char*`; anything else is the demangler's spelling of the parameter (the
metadata's C spelling where the demangled name does not list as many), with
`const`, `volatile`, spaces and one `&`, `&&` or `*` cut, so `const T&` and
`T*` read one `T`. A `void*` is `void`.

`_crossings_differ` compares two of these for `_dedup_method_chunks`.
"""
function _crossing_identities(functions, struct_types, ccall_param_type; concrete = _concrete_ctype)
    norm(t) = replace(replace(replace(String(t), r"\b(?:const|volatile)\b" => ""), r"\s+" => ""),
                      r"(?:&&|&|\*)$" => "")
    out = Dict{String,Vector{Tuple{Bool,String}}}()
    for func in functions
        mangled = String(get(func, "mangled", ""))
        isempty(mangled) && continue
        (_, listed, injected) = _overload_receiver(func, struct_types; name = false)
        raw = get(func, "parameters", Any[])
        own = listed ? raw[2:end] : raw
        dem = _demangled_param_types(String(get(func, "demangled", "")))
        (dem !== nothing && length(dem) == length(own)) || (dem = nothing)
        ids = Tuple{Bool,String}[]
        (listed || injected) && push!(ids, (true, norm(get(func, "class", ""))))
        for (j, p) in enumerate(own)
            c = String(get(p, "c_type", ""))
            ct = ccall_param_type(String(get(p, "julia_type", "Any")), c)
            push!(ids, (false, ct in _INTEGER_CTYPES ? "int:" * concrete(ct) :
                               ct in _CHAR_POINTER_CTYPES ? "char*" :
                               norm(dem === nothing ? c : dem[j])))
        end
        out[mangled] = ids
    end
    return out
end

"""
    _crossings_differ(a, b) -> Bool

Whether two functions of one Julia signature read some argument as different
C++ types (`_crossing_identities`): a position where they are not the same
type, neither is a `void*`, and they are not both receivers. Two receivers
are never compared: a member's entries can name a base and a derived class
(tinyxml2's two `~XMLComment` entries), and the receiver is the object either
way. Members of different classes under one name are told apart before this,
by their receivers' types (`_receiver_collision_groups`), and those the types
cannot tell apart are refused by symbol (`_dedup_method_chunks`' `refuse`).
A receiver beside a parameter is compared: the object, or what the static
function takes.
"""
function _crossings_differ(a, b)::Bool
    length(a) == length(b) || return false
    for ((ra, ta), (rb, tb)) in zip(a, b)
        (ra && rb) && continue
        (ta == tb || ta == "void" || tb == "void") && continue
        return true
    end
    return false
end

"""
    _deleting_destructor_doc(mangled, julia_name, only_one; virtual = false) -> String

The sentences a deleting destructor's (D0) docstring carries after "Wrapper
for": it frees, so the object must have come from the class's allocator and
must not be freed again; and whether the library has a non-deleting
destructor for the class (`<X>_destroy_<X>`), or this is the only one.
`virtual`: the call goes through the object's vtable
(`Compiler._virtual_destructor_plan`); without it, it runs this class's
destructor whatever the object is, and says so. Empty for anything else.
"""
function _deleting_destructor_doc(mangled::AbstractString, julia_name::AbstractString, only_one::Bool;
                                  virtual::Bool = false)
    _is_deleting_destructor(mangled) || return ""
    destroy = replace(julia_name, "_delete_" => "_destroy_"; count = 1)
    tail = only_one ?
        "The library has no non-deleting destructor for this class (its destructor is implicit), " *
        "so there is no `$destroy`." :
        "To end the object without freeing it, call `$destroy`."
    return "\n\n**The deleting destructor.** Runs the destructor and then frees the object " *
           "through the class's `operator delete`, so `this` must have come from that " *
           "allocator (`new`, or the class's own) and must not be freed again. $tail" *
           (virtual ? "" : " It runs this class's own destructor: right for an object that is exactly of this " *
                           "class, and not for one of a class derived from it, whose destructor would be skipped.")
end

"""
    _report_inline_constructors(plan)

The wrap report's lines for the inline constructors the build defined itself
(the metadata's `inline_constructors`, from
`Compiler.generate_inline_constructors`): the classes whose constructors the
forced unit emitted, the forced rows the unit's guard declined (an abstract
class, or a constructor not constructible from its declared parameters), and
the rows skipped before the unit with their reasons. Nothing for metadata
without the key, or with nothing to report. With `what = "member function"`
the same lines for the metadata's `inline_methods`. With `graph`, for a library
of a graph, a reason that names `[types] templates` names the table a graph
recipe has instead.
"""
function _report_inline_constructors(plan; what::String = "constructor", graph::Bool = false)
    plan isa AbstractDict || return
    forced = [f for f in get(plan, "forced", Any[]) if f isa AbstractDict]
    skipped = [s for s in get(plan, "skipped", Any[]) if s isa AbstractDict]
    # `emitted` is written by the build's second extraction; a row without it
    # was planned and never forced (a graph build runs no unit).
    emitted = [f for f in forced if get(f, "emitted", nothing) == true]
    # An `always_inline` (or trivial) constructor: inlined into every caller,
    # so no symbol, and made through a function of the unit
    # (`Compiler._inlined_constructor_rows`).
    inlined = [f for f in forced if get(f, "emitted", nothing) == false && get(f, "inlined", false) == true]
    declined = [f for f in forced if get(f, "emitted", nothing) == false && get(f, "inlined", false) != true]
    unforced = [f for f in forced if get(f, "emitted", nothing) === nothing]
    show(xs) = join(first(xs, 8), ", ") * (length(xs) > 8 ? ", …" : "")
    if !isempty(emitted)
        classes = sort!(unique(String[String(f["class"]) for f in emitted]))
        println("  wrap: $(length(emitted)) inline $(what)(s) of $(length(classes)) class(es) ",
                "declared in headers and defined by the build's forced unit: ", show(classes))
    end
    if !isempty(unforced)
        classes = sort!(unique(String[String(f["class"]) for f in unforced]))
        println("  wrap: $(length(unforced)) inline $(what)(s) of $(length(classes)) class(es) ",
                "declared in headers and defined by no translation unit; this build ran no forced unit: ",
                show(classes))
    end
    if !isempty(inlined)
        println("  wrap: $(length(inlined)) inline $(what)(s) the forced unit inlined (always_inline, or a trivial one: ",
                "no symbol of its own), bound through a function of the unit that makes the call: ",
                show(sort!(unique(String[String(f["class"]) for f in inlined]))))
    end
    if !isempty(declined)
        println("  wrap: $(length(declined)) inline $(what)(s) the forced unit declined ",
                "(", what == "constructor" ? "an abstract class, or not constructible from the declared parameters" :
                                             "no definition came out of the unit", "): ",
                show(sort!(unique(String[String(f["class"]) for f in declined]))))
    end
    if !isempty(skipped)
        # A compiler's message is one row's own; the report groups those and the
        # metadata keeps each message.
        by_reason = Dict{String,Vector{String}}()
        for s in skipped
            reason = String(get(s, "reason", "?"))
            # A header's failure is its own group: the row is not at fault.
            startswith(reason, Compiler._LEFT_OUT_HEADER) ?
                (reason = "its header does not compile, even after the library's other headers ($(_left_out_headers(reason)); " *
                          "each compiler message is in the metadata's $(what == "constructor" ? "inline_constructors" : "inline_methods"))") :
            # (The reason in metadata built before headers were settled.)
            startswith(reason, "its header does not compile on its own") ?
                (reason = "its header does not compile on its own (a fragment, or one that needs another included first; " *
                          "each compiler message is in the metadata's $(what == "constructor" ? "inline_constructors" : "inline_methods"))") :
            # A member no address of its stated type names (`Compiler._method_skip_reason`).
            (startswith(reason, "no overload of ") && occursin(" can be named by its address", reason)) ?
                (reason = "no overload of the stated parameters can be named by its address " *
                          "(each member and why is in the metadata's inline_methods)") :
            # A member whose header has no body for it (`Compiler._no_body_reason`):
            # one group, the header named per row in the metadata.
            (startswith(reason, "declared in ") && occursin(" with no body there", reason)) ?
                (reason = "declared in its header with no body there" *
                          (occursin("defined nowhere the library loads from", reason) ?
                           ", and defined nowhere the library loads from" : "") *
                          (occursin("which the unit leaves out", reason) ?
                           ", its body in a header the unit leaves out (each header and why is in the metadata's " :
                           " (if another header of the library defines it, name that header, the library's umbrella " *
                           "header, in [wrap] shim_headers; each header is in the metadata's ") *
                          "$(what == "constructor" ? "inline_constructors" : "inline_methods"))") :
            occursin("does not compile", reason) &&
                (reason = "does not compile in the unit (each compiler message is in the metadata's $(what == "constructor" ? "inline_constructors" : "inline_methods"))")
            push!(get!(() -> String[], by_reason, reason), String(get(s, "class", "?")))
        end
        for reason in sort!(collect(keys(by_reason)))
            classes = sort!(unique(by_reason[reason]))
            graph && (reason = replace(reason, "[types] templates" => "[graph.types.<target>] templates"))
            println("  wrap: $(length(classes)) class(es) with an inline $(what) left undefined, $reason: ",
                    show(classes))
        end
    end
    return
end

"The header a reason of `Compiler._left_out_reason` names."
function _left_out_headers(reason::AbstractString)::String
    m = match(r"\(([^:()]+): ", reason)
    return m === nothing ? "a header" : String(m.captures[1])
end

"""
    _report_unasked_classes(heap_meta)

The wrap report's lines for the classes the build's forced unit could not ask
the compiler about (`heap_constructors`' `skipped` rows marked `unasked`): their
header could not be in the unit, or the unit was given up. Each may be a class
C++ makes, and has no `Managed<X>(args...)` here.
"""
function _report_unasked_classes(heap_meta)
    by_reason = Dict{String,Vector{String}}()
    for s in get(heap_meta, "skipped", Any[])
        (s isa AbstractDict && get(s, "unasked", false) == true) || continue
        push!(get!(() -> String[], by_reason, String(get(s, "reason", "?"))), String(get(s, "class", "?")))
    end
    for reason in sort!(collect(keys(by_reason)))
        classes = sort!(unique(by_reason[reason]))
        println("  wrap: $(length(classes)) class(es) the build could not make an object of with C++ new, so no ",
                "`Managed<X>(args...)`, $reason: ", join(first(classes, 8), ", "), length(classes) > 8 ? ", …" : "")
    end
    return
end

"""
    _receiver_collision_groups(groups, recv_of, spell) -> Vector{Tuple{Vector{String},Vector{String}}}

The overload prediction's sets of member functions of DIFFERENT classes that
share one Julia name and relaxed signature (`groups`, keyed as
`_integer_width_overloads` keys them): `(members, untold)` per set, each a
sorted list of mangled symbols. `recv_of[symbol]` is `(class, position,
receiver type)` for every function with a receiver, and `spell` spells a
receiver type strictly (`_strict_param_spelling` with the classes deriving
from it).

Every receiver of `members` is strict: each member takes its own class's
object, and the members are as many methods. A receiver is `::Any`
otherwise, and two members' receivers are one position to Julia: one was
kept and ran on the other class's objects (a `[wrap.rename]` of `A::get`
and `B::get` to one name gave `get_value(A(1)) == 101`, `B::get`'s answer).
Only members of different classes: entries of one class (its destructor
variants, a base's symbol for a derived class's destructor) keep `::Any`.

`untold` is the members whose receiver the strict spelling cannot tell from
another's: `Any` (a class the module emits no type for, or a receiver the
loop types `Ptr{Cvoid}`), or the same spelling as a member of another class.
None of those is bound under the signature (`_dedup_method_chunks`'
`refuse`). A receiver spelled with a derived class's types is no overlap:
the derived class's own member is the more specific method, as in C++.
"""
function _receiver_collision_groups(groups, recv_of, spell)
    out = Tuple{Vector{String},Vector{String}}[]
    for key in sort!(collect(keys(groups)))
        syms = sort!(unique(String[m[1] for m in groups[key] if haskey(recv_of, m[1])]))
        length(unique(recv_of[s][1] for s in syms)) >= 2 || continue
        spelled = Dict{String,String}(s => spell(recv_of[s][3]) for s in syms)
        untold = String[s for s in syms
                        if spelled[s] == "Any" ||
                           any(o -> recv_of[o][1] != recv_of[s][1] && spelled[o] == spelled[s], syms)]
        push!(out, (syms, untold))
    end
    return out
end

"""
    _integer_width_overloads(functions, struct_types, ccall_param_type; concrete, bound, owners, is_enum)
        -> Dict{String,Set{Int}}

For each mangled symbol whose wrapper would share its Julia name and dispatch
signature with another C++ entry point, the positions in `func["parameters"]`
the set disagrees on: where the strict spellings (`_strict_param_spelling`)
of the members differ. The signature is predicted the way the function loop
builds it: integer parameters `Integer`, pointers and unbound names (an enum
among them) `Any`, a receiver `Any` in front when the loop would inject one,
and the name from `_julia_function_name`. A function the loop skips (varargs)
is not grouped.

It began with integers alone (2026-10-31) and the name kept: a width is the
Julia type the C alias names on this host (`concrete`, by default
`_concrete_ctype`): `int` and `long` are one width on LLP64, `long` and `long
long` on LP64. A set that differs only in the spelling of one width is not a
disagreement; it stays `::Integer` and `_dedup_method_chunks` folds it as it
always did, instead of two `function`s with one dispatch signature, which
precompilation refuses. Tests pass another map to drive both hosts. Pointer
and enum positions joined it when 52 of the Hub's 89 dropped C++ functions
were overloads that differed in a pointer's target or in an enum against a
pointer (pugixml's `append_child(xml_node_type)` beside `(const char*)`,
imgui's `GetID(const char*)` beside `(const void*)`, 2026-11-13).

Members of different classes in one set have their receivers strict too
(`_receiver_collision_groups`, 2026-12-12): the receiver's position is in the
result, `1` where the metadata lists `this` and `0` where the loop injects it,
and it is spelled with `derived` (the emitted classes that begin with the
receiver's class), so a derived object still reaches its base's member. The
members whose receivers that cannot tell apart are written into `refused`
(symbol => every member of the set), when a `Dict` is passed.

A reference to a class others derive from (`class_ref(symbol, position,
c_type, ccall type, spelling)`, which answers its strict spelling or
`nothing`) is `Any` in the relaxed key, as in the loop
(`_object_param_spelling`), and that spelling where the set disagrees on it.

`smart_ref(symbol, position)` is what a reference also takes for the class a
smart pointer points at (`_smart_ref_forms`). `spellings`, a `Dict`, is filled
with every function's arguments as the loop spells them, which
`_positions_taking_more` reads.
"""
function _integer_width_overloads(functions, struct_types, ccall_param_type;
                                  concrete = _concrete_ctype, bound = _ -> true,
                                  owners = _ -> String[], is_enum = _ -> false,
                                  string_param = _ -> false, object_address = _ -> false,
                                  value_ref_bytes = (_, _) -> 0, owned_value = (_, _) -> false,
                                  owned_ref = _ -> false, owned_class_ref = _ -> false,
                                  managed_ref = _ -> nothing,
                                  function_param = (_, _) -> nothing, view_param = (_, _, _, _) -> false,
                                  array_param = (_, _, _) -> nothing, fixed_param = (_, _, _) -> nothing,
                                  list_param = (_, _, _, _) -> nothing,
                                  stream_param = (_, _) -> nothing, text_form = (_, _) -> nothing,
                                  receiver_facing = Dict{String,Set{Int}}(),
                                  derived = _ -> String[], refused = nothing,
                                  class_ref = (_, _, _, _, _) -> nothing,
                                  smart_ref = (_, _) -> String[], spellings = nothing)
    # name and relaxed signature => (symbol, each parameter's type, what a receiver points at)
    groups = Dict{String,Vector{Tuple{String,Vector{String},String}}}()
    # symbol => (its class, where its receiver is in `func["parameters"]`:
    # 1 when listed, 0 when the loop injects it, and its type as the loop
    # spells it), for every function with a receiver
    recv_of = Dict{String,Tuple{String,Int,String}}()
    # symbol => its name, its arguments' relaxed types and its parameters' C ones (for `spellings`)
    seen = Dict{String,Any}()
    for func in functions
        get(func, "is_vararg", false) == true && continue
        raw = get(func, "parameters", Any[])
        func_name = String(get(func, "name", ""))
        mangled = String(get(func, "mangled", func_name))
        (jname, has_this, injects) = _overload_receiver(func, struct_types)
        if injects
            ip = _injected_receiver(func, struct_types)
            ip === nothing ||
                (recv_of[mangled] = (_receiver_class(func), 0,
                                       ccall_param_type(String(get(ip, "julia_type", "Any")), String(get(ip, "c_type", "")))))
        end
        # A container taken by value crosses by address and is spelled as a
        # pointer, here as in the loop (`_by_address_ctype`).
        ctypes = String[(ct = ccall_param_type(String(get(p, "julia_type", "Any")), String(get(p, "c_type", "")));
                         _by_address_ctype(ct, String(get(p, "c_type", ""));
                                           object_address = object_address(String(get(p, "c_type", ""))),
                                           value_ref_bytes = value_ref_bytes(ct, String(get(p, "c_type", ""))),
                                           owned_value = owned_value(ct, String(get(p, "c_type", ""))),
                                           owned_ref = owned_ref(String(get(p, "c_type", ""))),
                                           owned_class_ref = owned_class_ref(ct),
                                           managed_ref = managed_ref(ct),
                                           smart_forms = smart_ref(mangled, i)))
                        for (i, p) in enumerate(raw)]
        # A `std::string` parameter the wrapper builds from a Julia string
        # (`_string_param_plan`) is spelled `_STD_STRING_PARAM` here as in the
        # loop, so a `const char*` sibling is another kind and its own method.
        kinds = [string_param(String(get(raw[i], "c_type", ""))) ? _STD_STRING_PARAM :
                 _relaxed_param_kind(ctypes[i], bound) for i in eachindex(ctypes)]
        # A reference to a class others derive from (`_class_ref_name`) is
        # `::Any` here as in the loop, and where the set disagrees on it, the
        # spelling the loop gives it there (`_strict_param_spelling` with the
        # derived classes). The kinds below take precedence, as in the loop.
        for i in eachindex(ctypes)
            c = String(get(raw[i], "c_type", ""))
            string_param(c) && continue
            cr = class_ref(mangled, i, c, ccall_param_type(String(get(raw[i], "julia_type", "Any")), c), ctypes[i])
            cr === nothing && continue
            (ctypes[i], kinds[i]) = (cr, "Any")
        end
        # A view of characters a Julia string is taken for (`_view_param_plan`)
        # is what it was or a string, here as in the loop (`_view_param_spelling`).
        for i in eachindex(ctypes)
            c = String(get(raw[i], "c_type", ""))
            string_param(c) && continue
            view_param(mangled, i, ccall_param_type(String(get(raw[i], "julia_type", "Any")), c), c) &&
                (kinds[i] = _view_param_spelling(kinds[i]))
        end
        # A `std::function` parameter a Julia function is taken for
        # (`_std_function_plan`) is `::Any` here as in the loop, and where the
        # set disagrees on it, the spelling the loop gives it there.
        for i in eachindex(ctypes)
            fp = function_param(ccall_param_type(String(get(raw[i], "julia_type", "Any")), String(get(raw[i], "c_type", ""))),
                                String(get(raw[i], "c_type", "")))
            fp === nothing && continue
            (ctypes[i], kinds[i]) = (fp, "Any")
        end
        # An array a Julia vector is taken for (`_array_plan`) is what it was
        # or a vector here as in the loop (`_array_param_spelling`), and where
        # the set disagrees on it, the spelling the loop gives it there
        # (`_array_strict`), which tells two arrays apart by their elements.
        for i in eachindex(ctypes)
            c = String(get(raw[i], "c_type", ""))
            (string_param(c) || function_param(ccall_param_type(String(get(raw[i], "julia_type", "Any")), c), c) !== nothing) && continue
            ap = array_param(mangled, i, c)
            ap === nothing && continue
            # (A container's spellings are its plan's: `_container_param_spelling`.)
            (ctypes[i], kinds[i]) = ap isa NamedTuple ?
                (ap.strict(_strict_param_spelling(ctypes[i]; bound, owners, is_enum)), ap.relaxed(kinds[i])) : (ap, _array_param_spelling(kinds[i]))
        end
        # A fixed array a Julia tuple is taken for (`_fixed_type_plan`) is what
        # it was, a tuple or a `Ref` of one, here as in the loop
        # (`_fixed_param_spelling`).
        for i in eachindex(ctypes)
            xp = fixed_param(mangled, i, String(get(raw[i], "c_type", "")))
            xp === nothing && continue
            kinds[i] = _fixed_param_spelling(kinds[i], xp.plan, xp.strict)
        end
        # A list of initial values a Julia vector or tuple is taken for
        # (`_list_plan`) is what it was, a vector or a tuple, here as in the
        # loop (`_list_param_spelling`).
        for i in eachindex(ctypes)
            c = String(get(raw[i], "c_type", ""))
            lp = list_param(mangled, i, ccall_param_type(String(get(raw[i], "julia_type", "Any")), c), c)
            lp === nothing || (kinds[i] = _list_param_spelling(kinds[i], lp.plan, lp.how))
        end
        # A standard stream a Julia `IO` is taken for is what it was, an `IO`
        # or a stream that lasts, here as in the loop (`_stream_param_spelling`).
        for i in eachindex(ctypes)
            st = stream_param(mangled, i)
            st === nothing || (kinds[i] = _stream_param_spelling(kinds[i], st.plan, st.text))
        end
        # Text of another kind a Julia string is taken for, or a string the
        # function writes (`_text_positions`), here as in the loop.
        for i in eachindex(ctypes)
            tf = text_form(mangled, i)
            tf === nothing || (kinds[i] = _with_text_form(kinds[i], tf))
        end
        # Where another overload's receiver is, no untyped pointer, here as
        # in the loop (`_receiver_overload_positions`).
        for i in get(receiver_facing, mangled, _NO_POSITIONS)
            i <= length(kinds) && (kinds[i] = _untyped_pointer_dropped(kinds[i]))
        end
        injects && pushfirst!(kinds, "Any")
        # A receiver DWARF supplied is position 1 of `ctypes`; it is never a
        # strict position (below), so it is recorded as such, and what it
        # points at is kept beside it.
        receiver = has_this ? ctypes[1] : ""
        has_this && (recv_of[mangled] = (_receiver_class(func), 1, receiver))
        has_this && (ctypes[1] = "this")
        spellings === nothing || (seen[mangled] = (jname, has_this, injects, kinds, ctypes))
        push!(get!(() -> Tuple{String,Vector{String},String}[], groups, jname * "(" * join(kinds, ",") * ")"),
              (mangled, ctypes, receiver))
    end
    spell(t) = t in _INTEGER_CTYPES ? concrete(t) :
               _concrete_sig_type(_strict_param_spelling(t; bound, owners, is_enum))
    # ...at a member's position, as the loop spells it there.
    spellat(m, i) = (s = spell(m[2][i]);
                     i in get(receiver_facing, m[1], _NO_POSITIONS) ? _untyped_pointer_dropped(s) : s)
    strict = Dict{String,Set{Int}}()
    # Members of DIFFERENT classes under one name and signature
    # (`_receiver_collision_groups`): each receiver takes its class's object.
    for (syms, untold) in _receiver_collision_groups(groups, recv_of, ct -> _concrete_sig_type(
            _strict_param_spelling(ct; bound, owners, is_enum, derived)))
        for s in syms
            push!(get!(() -> Set{Int}(), strict, s), recv_of[s][2])
        end
        if refused !== nothing
            for s in untold
                refused[s] = syms
            end
        end
    end
    for (_, members) in groups
        length(unique(first.(members))) >= 2 || continue
        n = length(members[1][2])
        all(m -> length(m[2]) == n, members) || continue
        for i in 1:n
            # The receiver stays `::Any`, whatever the metadata says it
            # points at: two entries of one destructor attributed to a base
            # and a derived class differ only there (tinyxml2's
            # `~XMLComment` entries, one carrying `XMLNode`'s D2 symbol),
            # and typing it would take the `::Any` receiver every caller
            # passes a `Ptr{Cvoid}` or a `Managed` object to.
            if any(m -> m[2][i] == "this", members)
                # A receiver BESIDE a parameter: a member function and a
                # static (or free) function of one name and as many
                # arguments once `this` is counted (ROOT's
                # `TDataType::GetTypeName()` beside the static
                # `GetTypeName(EDataType)`). The other function's parameter
                # takes its strict spelling there, which tells it from an
                # object; the receiver itself stays `::Any`. Not where that
                # spelling is `Any` (a `void*`, a name nothing emits), nor
                # where it is what a receiver here is (a static taking a
                # pointer to the class beside the member): the two are one
                # signature to Julia, and the dedup keeps one.
                all(m -> m[2][i] == "this", members) && continue
                receivers = Set{String}(spell(m[3]) for m in members if m[2][i] == "this")
                for m in members
                    m[2][i] == "this" && continue
                    s = spellat(m, i)
                    (s == "Any" || s in receivers) && continue
                    push!(get!(() -> Set{Int}(), strict, m[1]), i)
                end
                continue
            end
            # Two spellings of one type (`int`/`long` on LLP64, `char*` of
            # either sign) are one type.
            length(Set(spellat(m, i) for m in members)) >= 2 || continue
            for m in members
                push!(get!(() -> Set{Int}(), strict, m[1]), i)
            end
        end
    end
    # Every argument as the loop will spell it, for `_positions_taking_more`.
    if spellings !== nothing
        for (mangled, (jname, has_this, injects, kinds, ctypes)) in seen
            shift = injects ? 1 : 0
            at = get(strict, mangled, _NO_POSITIONS)
            types = String[(i - shift in at && i > shift && ctypes[i-shift] != "this") ? spellat((mangled, ctypes), i - shift) : kinds[i]
                           for i in eachindex(kinds)]
            spellings[mangled] = (name = jname, shift = shift, receiver = has_this || injects, types = types)
        end
    end
    return strict
end

"""
    _text_overload_positions(functions, ccall_param_type, takes_text) -> Dict{String,Set{Int}}

For each mangled symbol, the positions in `func["parameters"]` where another
C++ function of the same Julia name and as many parameters ALSO takes text
(`takes_text(c_type, ccall type)`: a `const char*`, a `std::string` the
wrapper builds, a view of characters). A receiver the metadata lists is not
counted, so a member whose `this` DWARF gave lines up with one whose `this`
the loop injects.

A view of characters takes no Julia string at such a position
(`_view_param_plan` is not asked there), unless the overloads' arguments leave
every call one function anyway (`_views_taking_strings`): the string goes where it
went before there were views, to the `const char*` or the `std::string`. Two methods that
each took any string at one position would be ambiguous for a `String`, and
pugixml's `append_child(const char*)`, already told apart from
`append_child(xml_node_type)` by a spelling that names `AbstractString`, was
exactly that beside `append_child(std::string_view)` (2026-12-05).
"""
function _text_overload_positions(functions, ccall_param_type, takes_text)
    groups = Dict{Tuple{String,Int},Vector{Tuple{String,Int,Vector{Bool}}}}()
    for func in functions
        get(func, "is_vararg", false) == true && continue
        raw = get(func, "parameters", Any[])
        func_name = String(get(func, "name", ""))
        mangled = String(get(func, "mangled", func_name))
        class_name = String(get(func, "class", ""))
        jname = get(func, "is_method", false) == true && !isempty(class_name) ? "$(class_name)_$(func_name)" : func_name
        jname = _julia_function_name(jname, mangled)
        skip = (!isempty(raw) && get(raw[1], "name", "") == "this") ? 1 : 0
        text = Bool[takes_text(String(get(p, "c_type", "")),
                               ccall_param_type(String(get(p, "julia_type", "Any")), String(get(p, "c_type", ""))))
                    for p in raw[skip+1:end]]
        push!(get!(() -> Tuple{String,Int,Vector{Bool}}[], groups, (jname, length(text))), (mangled, skip, text))
    end
    out = Dict{String,Set{Int}}()
    for key in sort!(collect(keys(groups)))
        members = groups[key]
        length(unique(first.(members))) >= 2 || continue
        for j in 1:key[2]
            # ...counted by symbol: one function listed twice is one.
            length(unique(m[1] for m in members if m[3][j])) >= 2 || continue
            for (mangled, skip, text) in members
                text[j] && push!(get!(() -> Set{Int}(), out, mangled), j + skip)
            end
        end
    end
    return out
end

"""
What a `const char*` position takes beside an overload that takes a
`std::string` there (`_string_beside_char_pointer`): `_CHAR_POINTER_UNION`
without `AbstractString`, so a pointer to characters, a `Cstring` and a byte
vector still reach the `const char*` overload, and a Julia string the
`std::string` one.
"""
const _CHAR_POINTER_BYTES = "Union{Cstring, Ptr{UInt8}, Ptr{Int8}, AbstractVector{UInt8}}"

# Whether a position's spelling is a `std::string` parameter the wrapper
# builds from a Julia string (`_STD_STRING_PARAM`, and the same where another
# overload's receiver faces it, `_untyped_pointer_dropped`).
_builds_std_string(t::AbstractString) =
    t == _STD_STRING_PARAM || t == _untyped_pointer_dropped(_STD_STRING_PARAM)

# `line`, whose argument list opens at the end of `head`, with the arguments
# at `positions` spelled `_CHAR_POINTER_BYTES` where they are spelled
# `_CHAR_POINTER_UNION`, every other byte as it was; `nothing` where the
# line cannot be read so.
function _narrowed_definition_line(line::String, head::String, positions)::Union{Nothing,String}
    startswith(line, head) || return nothing
    inner = _paren_contents(line, ncodeunits(head))
    (inner === nothing || occursin(';', inner)) && return nothing
    pieces = String.(_split_toplevel_commas(inner))
    for j in positions
        (1 <= j <= length(pieces) && endswith(pieces[j], "::" * _CHAR_POINTER_UNION)) || return nothing
        pieces[j] = chopsuffix(pieces[j], _CHAR_POINTER_UNION) * _CHAR_POINTER_BYTES
    end
    return head * join(pieces, ",") * line[ncodeunits(head) + ncodeunits(inner) + 1:end]
end

# One `function` line's positional arguments, `(name, type)` each, the type
# `Any` where none is written; `nothing` for a line this cannot read.
function _definition_arguments(line::AbstractString, head::AbstractString)
    args = _paren_contents(line, ncodeunits(head))
    args === nothing && return nothing
    pos = strip(first(split(args, ';'; limit = 2)))
    out = Tuple{String,String}[]
    isempty(pos) && return out
    for a in _split_toplevel_commas(pos)
        a = strip(first(split(a, '='; limit = 2)))
        parts = split(a, "::"; limit = 2)
        push!(out, (String(strip(parts[1])), length(parts) == 2 ? String(strip(parts[2])) : "Any"))
    end
    return out
end

"""
    _string_beside_char_pointer(chunk_lists) -> Vector{NTuple{3,String}}

Where a Julia string goes when one overload takes a `const char*` and another
a `std::string` at the same position: to the `std::string` one, which carries
the length (a string with a NUL inside arrives whole). This is what already
happens where the `const char*` position is `::Any` (no overload set
disagrees on it): the `std::string` method (`_STD_STRING_PARAM`) is the more
specific one. Where the set disagrees (beside an enum, an integer), the
`const char*` position is strict, `_CHAR_POINTER_UNION`, which names
`AbstractString` as `_STD_STRING_PARAM` does, and neither method is more
specific for a `String`: jsoncpp's `Value(const char*)` beside
`Value(const std::string&)` and `Value(ValueType)` was a `MethodError` (an
ambiguity) for `Value(p, "text")`.

**The condition, read off the final text** (every `function` definition of
the chunks in `chunk_lists`, after the dedup): two methods of one Julia name
and as many positional arguments whose argument types are equal at every
position but one, `j`, where one is spelled `_CHAR_POINTER_UNION` and the
other a `std::string` the wrapper builds (`_builds_std_string`). Equal
means equal as the dedup keys them (`_concrete_sig_type`). There the first
takes `_CHAR_POINTER_BYTES` at `j`, in its definition and in its docstring's
signature line, and nothing else changes.

**Why no call that works today moves.** The two methods differ only at `j`,
so for any call with a string at `j` that the first applies to, the second
applies too, and neither union is more specific than the other: such a call
was an ambiguity, or reached a third method more specific than both, which
it still reaches. A call with anything but a string at `j` finds the same
methods applicable as before. A pair that differs at a second position is
left alone: `f(const char*, int)` beside `f(const std::string&, double)`, or
two string positions, where a call can reach the `const char*` method today
through the other position, and taking `AbstractString` away from it would
make that call an error.

  * A `std::string` position the wrapper does not build (no constructor
    facts: `_string_param_plan` is not a plan) is not spelled
    `_STD_STRING_PARAM`, and its `const char*` sibling keeps taking strings.
  * A view of characters beside both takes no string there already
    (`_text_overload_positions`), and does not take part.
  * Where the class deletes the `std::string` overload for a temporary
    (`_kept_string_positions`), the string reaches that overload, whose body
    refuses it with an `ArgumentError` saying to pass a lasting string
    (`std_string(text)`): never the `const char*` overload, which would keep
    a pointer into the Julia string. A call that was an ambiguity is now that
    error.

Returns `(name, position, signature)` for each method changed, for the wrap
report. The overload prediction (`_integer_width_overloads`) does not need
it: the `const char*` position is strict either way, and its spelling still
differs from every sibling's.
"""
function _string_beside_char_pointer(chunk_lists)::Vector{NTuple{3,String}}
    head_re = r"^function\s+([A-Za-z_][A-Za-z0-9_!.]*)\("
    # (list, chunk, line, name, arguments) per definition
    defs = Tuple{Int,Int,Int,String,Vector{Tuple{String,String}}}[]
    for (l, chunks) in enumerate(chunk_lists), (c, chunk) in enumerate(chunks)
        occursin("function ", chunk) || continue
        for (k, line) in enumerate(split(chunk, '\n'))
            m = match(head_re, line)
            m === nothing && continue
            args = _definition_arguments(line, m.match)
            args === nothing && continue
            push!(defs, (l, c, k, String(m.captures[1]), args))
        end
    end
    groups = Dict{Tuple{String,Int},Vector{Int}}()
    for (i, d) in enumerate(defs)
        push!(get!(() -> Int[], groups, (d[4], length(d[5]))), i)
    end
    narrow = Dict{Int,Set{Int}}()      # definition => positions
    for key in sort!(collect(keys(groups)))
        members = groups[key]
        length(members) >= 2 || continue
        types = Dict(i => String[_concrete_sig_type(t) for (_, t) in defs[i][5]] for i in members)
        for a in members, b in members
            a == b && continue
            ta, tb = types[a], types[b]
            differ = [k for k in eachindex(ta) if ta[k] != tb[k]]
            length(differ) == 1 || continue
            j = differ[1]
            (defs[a][5][j][2] == _CHAR_POINTER_UNION && _builds_std_string(defs[b][5][j][2])) || continue
            push!(get!(() -> Set{Int}(), narrow, a), j)
        end
    end
    changed = NTuple{3,String}[]
    isempty(narrow) && return changed
    # Rewritten line by line: the definition, and its docstring's signature
    # line (`    name(args) -> …`, the arguments spelled as the definition's).
    for (l, chunks) in enumerate(chunk_lists), c in eachindex(chunks)
        here = [i for i in sort!(collect(keys(narrow))) if defs[i][1] == l && defs[i][2] == c]
        isempty(here) && continue
        lines = split(chunks[c], '\n')
        for i in here
            (_, _, k, name, args) = defs[i]
            js = narrow[i]
            line = _narrowed_definition_line(String(lines[k]), "function " * name * "(", js)
            line === nothing && continue
            old = String(lines[k])
            lines[k] = line
            # The docstring's signature line above it, where its arguments
            # are the definition's.
            for d in k-1:-1:1
                startswith(lines[d], "function ") && break
                startswith(lines[d], "    " * name * "(") || continue
                _definition_arguments(lines[d], "    " * name * "(") == args || continue
                dl = _narrowed_definition_line(String(lines[d]), "    " * name * "(", js)
                dl === nothing || (lines[d] = dl)
                break
            end
            for j in sort!(collect(js))
                push!(changed, (name, string(j), String(strip(chopprefix(old, "function ")))))
            end
        end
        chunks[c] = join(lines, '\n')
    end
    return changed
end

"A C++ string object a Julia caller holds and may have written: `std_string(text)`'s, and an STL wrapper's."
const _STRING_OBJECT = "Union{RepliBuild.StdStrings.StdString, RepliBuild.STLWrappers.CppString}"

"""
    _string_object_twins!(func_chunks) -> Vector{String}

Where one overload takes a `const std::string&` and another, its twin, the
same parameters with `std::string&` there, C++ gives a string object that is
not `const` to the twin and a temporary to the first. A Julia string is a
temporary (the wrapper builds one for the call), so it goes to the `const&`
overload, as it did. A string object Julia holds (`_STRING_OBJECT`) went
there as well, `_STD_STRING_PARAM` being the more specific spelling, and
`grow(std::string&)` was never reached with one. The twin's chunk gets one
more method, for string objects at those positions, that calls the twin.

So neither overload is dropped, unlike a vector's (`_array_const_shadowed`):
there the twin takes a Julia vector too, by copy in and copy back, and here it
cannot take a Julia string, which is immutable. A pointer keeps going where
it went (`Ptr{Cvoid}` to the `const&` overload): nothing says whether what it
points at may be written.

Read off the final text, after the dedup: two definitions of one name and
arity whose argument types are equal at every position but some, where one
builds a `std::string` (`_builds_std_string`) and the other takes `Any` and
its body converts the argument as a string (`Declared{:var"basic_string<char…"}`).
Returns the names given such a method.
"""
function _string_object_twins!(func_chunks)::Vector{String}
    head_re = r"^function\s+([A-Za-z_][A-Za-z0-9_!.]*)\("
    defs = Dict{Tuple{String,Int},Vector{Any}}()
    for (c, chunk) in enumerate(func_chunks)
        occursin("function ", chunk) || continue
        lines = split(chunk, '\n')
        for (k, line) in enumerate(lines)
            m = match(head_re, line)
            m === nothing && continue
            args = _definition_arguments(line, m.match)
            args === nothing && continue
            stop = something(findnext(==("end"), lines, k), length(lines))
            push!(get!(() -> Any[], defs, (String(m.captures[1]), length(args))), (c, args, join(view(lines, k:stop), '\n')))
        end
    end
    named = String[]
    for key in sort!(collect(keys(defs)))
        members = defs[key]
        length(members) >= 2 || continue
        written = Set{String}()
        for (_, builds, _) in members, (c, args, body) in members
            js = [j for j in 1:key[2] if _builds_std_string(builds[j][2]) && args[j][2] == "Any" &&
                  occursin(Regex("JITManager\\.Declared\\{:var\"(?:std::)?(?:__cxx11::|__1::)?basic_string<char,[^\"]*\"\\}\\}, " *
                                 "(?:" * args[j][1] * "|RepliBuild\\.CxxTexts\\.given\\(_rb_u$(j)\\))\\)"), body)]
            isempty(js) && continue
            all(j in js || _concrete_sig_type(builds[j][2]) == _concrete_sig_type(args[j][2]) for j in 1:key[2]) || continue
            sig = join((a[1] * "::" * (j in js ? _STRING_OBJECT : a[2]) for (j, a) in enumerate(args)), ", ")
            sig in written && continue
            push!(written, sig)
            func_chunks[c] *= "# A string object that is not const goes to this overload, as in C++; a Julia string to the const one\n" *
                              "$(key[1])($sig) =\n    Base.invoke($(key[1]), Base.Tuple{$(join(last.(args), ", "))}, " *
                              "$(join(first.(args), ", ")))\n\n"
            push!(named, key[1])
        end
    end
    return unique!(named)
end

"""
    _rvalue_shadowed(functions) -> Set{String}

The mangled symbols of overloads taking an rvalue reference (`T&&`) where
another overload of the same name takes the same parameters by lvalue
reference (`const T&`, `T&`). Julia has no rvalue: a caller passes a `Ref`
to either, and both are one Julia signature. The move overload steals from
its argument, so when `_dedup_method_chunks` kept it (msdfgen's
`Shape::addContour(Contour&&)`, pugixml's `xpath_node_set(xpath_node_set&&)`)
a caller copying an object emptied it. These are not emitted; the lvalue
overload is the one a Julia caller means. A `T&&` overload with no lvalue
twin is emitted as before.
"""
function _rvalue_shadowed(functions)::Set{String}
    norm(c) = replace(replace(String(c), r"\b(const|volatile)\b\s*" => ""), r"\s+" => "")
    key(f) = (String(get(f, "name", "")), String(get(f, "class", "")),
              [replace(norm(get(p, "c_type", "")), "&&" => "&") for p in get(f, "parameters", Any[])])
    lvalue = Set{Any}()
    for f in functions
        any(p -> endswith(norm(get(p, "c_type", "")), "&&"), get(f, "parameters", Any[])) && continue
        push!(lvalue, key(f))
    end
    out = Set{String}()
    for f in functions
        any(p -> endswith(norm(get(p, "c_type", "")), "&&"), get(f, "parameters", Any[])) || continue
        key(f) in lvalue && push!(out, String(get(f, "mangled", "")))
    end
    return out
end

"""
    _rvalue_member_shadowed(functions) -> Set{String}

The mangled symbols of member functions declared `&&` (`T&& value() &&`)
where the class has the same member for an object that is no temporary
(`value() &`, `value() const &`): the same qualified name and parameters, as
`_member_form` reads them off the demangled symbols. Both are one Julia
signature, and the dedup keeps the last in nm's order, which lists
`value() &&` after `value() const &` (and before `value() &`): the one kept
emptied the object. Every object a Julia caller holds is an lvalue, which C++ gives to
the other. A `&&` member with no such twin is emitted, and so is one with a
Julia name of its own (a `[wrap.rename]` key on its symbol). A default-argument
entry point stands for the member it calls, as in `_const_shadowed`.
"""
function _rvalue_member_shadowed(functions)::Set{String}
    rows = Tuple{Any,Bool,String}[]                 # what it is, declared `&&`, symbol
    for f in functions
        d = get(f, "default_arguments", nothing)
        mangled = String(get(f, "mangled", ""))
        (sym, omitted) = d isa AbstractDict ? (String(get(d, "of", "")), Int(get(d, "omitted", 0))) : (mangled, 0)
        # Only a member's symbol with a ref-qualifier (`_ZNR`, `_ZNKO`, …) is asked about.
        occursin(r"^_ZN[VK]*[RO]", sym) || continue
        fm = _member_form(sym, d isa AbstractDict ? nothing : get(f, "demangled", nothing))
        fm === nothing && continue
        class = String(get(f, "class", ""))
        name = String(get(f, "name", ""))
        jname = _julia_function_name(isempty(class) ? name : "$(class)_$(name)", mangled)
        push!(rows, ((fm.key[1], fm.key[2], omitted, jname), endswith(fm.key[3], "&&"), mangled))
    end
    lvalue = Set{Any}(k for (k, rref, _) in rows if !rref)
    return Set{String}(m for (k, rref, m) in rows if rref && k in lvalue)
end

"""
    _member_form(symbol, demangled = nothing) -> Union{Nothing,NamedTuple}

Which member function `symbol` is, for pairing a `const` member with its twin
(`_const_shadowed`): `(key, isconst)`, read off the demangled symbol (the
demangler's text, `demangled` where it gives none). `key` is the qualified
name with no return type and no ABI tag, the parameters, and the qualifiers
after the parameter list other than `const` (`&`, `&&`, `volatile`);
`isconst` says the member is `const`.

Read from the demangling, not from the symbol: a function template mangles
its return type, and a `const` twin's return differs in `const` (yaml-cpp's
`Node::operator[]<Key>`: `_ZNK4YAML4NodeixIiEEKS0_RKT_` beside
`_ZN4YAML4NodeixIiEES0_RKT_`), so the two symbols are not one `K` apart. The
demangler spells every parameter as the compiler means it, typedefs resolved.

A class parameter taken by value and one taken by `const&` are one parameter
here (`_twin_param`): a Julia caller hands either the same value and neither
call changes it (nlohmann/json's `operator[](key_type)` beside
`operator[](const key_type&) const`, one Julia method). A scalar or a pointer
is not: by `const&` its Julia position is a `Ref`, another method.

`nothing` where the demangling has no parameter list of its own.
"""
function _member_form(symbol::AbstractString, demangled = nothing)
    d = _demangle(symbol)
    d === nothing && (d = demangled)
    d === nothing && return nothing
    d = String(d)
    (open, _) = _param_list_paren(d)
    open == 0 && return nothing
    close = _matching_paren(d, open)
    close == 0 && return nothing
    tail = d[nextind(d, close):end]
    # A local entity's scope follows its enclosing function's list.
    occursin("::", tail) && return nothing
    prefix = replace(_strip_return_type(strip(d[1:prevind(d, open)])), r"\[abi:[^\]]*\]" => "")
    inner = strip(d[nextind(d, open):prevind(d, close)])
    params = isempty(inner) ? String[] : String[_twin_param(p) for p in _split_depth0_commas(inner)]
    quals = replace(replace(tail, r"\bconst\b" => ""), r"\s+" => "")
    return (key = (replace(prefix, r"\s+" => ""), params, quals), isconst = occursin(r"\bconst\b", tail))
end

# The C++ arithmetic types, as the demangler spells them.
const _TWIN_SCALAR = r"^(?:(?:un)?signed|bool|char|wchar_t|char8_t|char16_t|char32_t|short|int|long|float|double|__int128|__float128|_Float\d+|decltype\(nullptr\)|std::nullptr_t|\s)+$"

"""
    _twin_param(p) -> String

A demangled parameter as `_member_form` compares it: no whitespace, and a
class type by `const&` (`T const&`) read as the class by value (`T`). A
scalar (`int const&`) and a pointer (`T* const&`) keep their reference.
"""
function _twin_param(p::AbstractString)::String
    s = String(strip(p))
    m = match(r"^(.*\S)\s*const\s*&$", s)
    if m !== nothing
        t = String(m.captures[1])
        bare = String(strip(replace(t, r"\bconst\b" => "")))
        (occursin(_TWIN_SCALAR, bare) || endswith(bare, "*")) || (s = t)
    end
    return replace(s, r"\s+" => "")
end

"""
    _const_shadowed(functions, reads_value; emitted, callable, is_enum, structs, record_abi) -> Set{String}

The mangled symbols of `const` member functions that are not emitted because
their twin that is not `const` is: the same class, name, parameters and other
qualifiers, as `_member_form` reads them off the demangled symbols (`T&
at(int)` beside `const T& at(int) const`; a member function template's pair;
`f(T)` beside `f(const T&) const` for a class `T`, not for an enum, which the
rows tell by `is_enum` of the by-value parameter's Julia type).

Both are one Julia signature, and `_dedup_method_chunks` kept whichever came
last, which was always the `const` one: the metadata follows nm's sorted
demangled listing, where `f(int) const` sorts after `f(int)`. C++ calls the
twin that is not `const` on an object that is not `const`, and that is every
object a Julia caller holds. Where the two only differ in the constness of
what they hand back it made no difference; where they do different things it
did. jsoncpp's `Value::operator[](key)` adds a missing member and its `const`
twin returns the library's one shared null value, so from Julia `root["key"]`
never added a member (the Hub's jsoncpp audit, 2026-12-07). The pair was first
found by dropping the `K` of `_ZNK…`, which missed three shapes (2026-12-12):
a member function template, whose symbol carries its return type (yaml-cpp's
`Node::operator[]<Key>`: `m[1] = 5` raised "invalid node"); a class parameter
by value beside one by `const&` (nlohmann/json's `operator[](key_type)`: a
missing key aborted the process); and a pair returning two different records
(toml++'s `iterator begin()` beside `const_iterator begin() const`), which the
old rule kept on purpose and should not have.

The `const` twin is kept where it hands Julia a value and the twin does not
hand one of the same kind (`kind`, ranked native > record > address):
  * native: a scalar or an enum by value, and what `reads_value(c_type)` says
    the wrapper reads into a Julia value (text from a `std::string` by value or
    by `const&`, a vector from a `std::vector<T>` by value or by `const&`, a
    fixed array as a tuple);
  * record: a record by value, as `FunctionGen.by_value_crossing` of the
    return says against `structs` and `record_abi` (anything but `:direct`
    and `:enum`; a standard container the wrapper does not read), never the
    spelling alone;
  * address: a pointer, a reference the wrapper does not read, `void`.
So a native value beside an address (`float operator[](int) const` beside
`float& operator[](int)`) or beside a record (a proxy: `bool
operator[](size_t) const` beside `reference operator[](size_t)`), and a
record beside an address (bullet3's `const btAlignedObjectArray<T*>
getOverlappingPairs() const` beside its `&` twin), keep the `const` one. Two
of one kind (`const_iterator` / `iterator`, `const Node` / `Node`, two
addresses) are a pair, and the twin is called, as C++ calls it.
It is also kept where the twin is not emitted (`emitted(mangled)`), where the
wrapper refuses the twin and not it (`callable(func)`: a record by value with
no layout), and where the two have different Julia names, which is how a
recipe keeps both: a `[wrap.rename]` key on the `const` twin's symbol.

A default-argument entry point stands for the member it calls
(`default_arguments`: `of`, `omitted`), so one that calls a `const` member is
not emitted beside the one that calls the twin with as many arguments left
out. `_rvalue_shadowed` and `_array_const_shadowed` are the same rule for a
`T&&` and for a vector the function writes.
"""
function _const_shadowed(functions, reads_value; emitted = _ -> true, callable = _ -> true,
                         is_enum = _ -> false, structs = Dict{String,Any}(),
                         record_abi = Dict{String,Any}())::Set{String}
    FG = JLCSIRGenerator.FunctionGen
    # What a row stands for: a member's own symbol, or for a default-argument
    # entry point the member it calls and how many arguments it leaves out.
    ident(f) = begin
        d = get(f, "default_arguments", nothing)
        d isa AbstractDict ? (String(get(d, "of", "")), Int(get(d, "omitted", 0))) :
                             (String(get(f, "mangled", "")), 0)
    end
    jname(f) = begin
        n = String(get(f, "name", ""))
        c = String(get(f, "class", ""))
        _julia_function_name(get(f, "is_method", false) == true && !isempty(c) ? "$(c)_$(n)" : n,
                             String(get(f, "mangled", n)))
    end
    ret(f) = begin
        r = get(f, "return_type", nothing)
        String(something(r isa AbstractDict ? get(r, "c_type", nothing) : nothing, "void"))
    end
    # What a return hands Julia: 2, a value Julia has natively (one the
    # wrapper reads: text, a vector, a tuple; or a scalar or an enum by
    # value); 1, a record by value, as the crossing verdict says (a container
    # too, unless it is read); 0, an address (`void`, a pointer, a reference).
    kind(c) = begin
        reads_value(c) && return 2
        t = String(strip(FG._strip_top_cv(String(c))))
        (isempty(t) || t == "void" || occursin(r"[*&]", FG._outside_template_args(t))) && return 0
        get_stl_container_size(t) > 0 && return 1
        FG.by_value_crossing(t, structs, record_abi; ret = true)[1] in (:direct, :enum) ? 2 : 1
    end
    # A parameter one row takes by value and the other by `const&` is one
    # parameter only for a class (`_twin_param`); the demangling cannot tell
    # an enum from a class, the rows can (`is_enum` of its Julia type).
    byref(c) = endswith(strip(String(c)), "&")
    alike_by_value(f, g) = begin
        pf = get(f, "parameters", Any[])
        pg = get(g, "parameters", Any[])
        length(pf) == length(pg) || return true
        for (a, b) in zip(pf, pg)
            (ca, cb) = (String(get(a, "c_type", "")), String(get(b, "c_type", "")))
            byref(ca) == byref(cb) && continue
            v = byref(ca) ? b : a
            is_enum(String(get(v, "julia_type", ""))) && return false
        end
        return true
    end
    # Each member's form, from its own row's demangling where it has one.
    demangled_of = Dict{String,String}()
    for f in functions
        haskey(f, "default_arguments") && continue
        d = get(f, "demangled", nothing)
        d isa AbstractString && (demangled_of[String(get(f, "mangled", ""))] = String(d))
    end
    forms = Dict{String,Any}()
    form(sym) = get!(() -> _member_form(sym, get(demangled_of, sym, nothing)), forms, sym)
    # The rows that are not `const`, by what they stand for: a member's form
    # and how many arguments are left out.
    twins = Dict{Any,Vector{Any}}()
    for f in functions
        (sym, omitted) = ident(f)
        fm = form(sym)
        (fm === nothing || fm.isconst) && continue
        push!(get!(() -> Any[], twins, (fm.key, omitted)), f)
    end
    out = Set{String}()
    for f in functions
        (sym, omitted) = ident(f)
        fm = form(sym)
        (fm === nothing || !fm.isconst) && continue
        for g in get(twins, (fm.key, omitted), Any[])
            emitted(String(get(g, "mangled", ""))) || continue
            jname(f) == jname(g) || continue
            alike_by_value(f, g) || continue
            # The `const` one hands Julia a value the twin does not hand of that kind.
            kind(ret(f)) > kind(ret(g)) && continue
            # The wrapper can call the `const` one and refuses the twin.
            (callable(f) && !callable(g)) && continue
            push!(out, String(get(f, "mangled", "")))
            break
        end
    end
    return out
end

import ..Compiler: _demangle, _param_list_paren, _matching_paren, _split_depth0_commas, _is_vtable_only,
                   _complete_object_constructor, _strip_return_type

"""
    _structor_variant(func) -> Union{Nothing,Tuple{Symbol,Char}}

`(:ctor, v)` or `(:dtor, v)` for a constructor or destructor row of the
metadata, `v` the Itanium variant its symbol names: a constructor's `C1`
(complete object) or `C2` (base object), a destructor's `D0` (deleting), `D1`
(complete object) or `D2` (base object). `nothing` for any other function, for
a default-argument function standing under a constructor's name (its symbol is
`replibuild_default::`'s), and for a symbol the marker cannot be read from.

A destructor takes no parameters, so its marker closes the symbol (`…D1Ev`,
as `_is_deleting_destructor` reads it). A constructor's is the one `C<digit>`
before an `E`, `I` or `B`; where an identifier holds another (`C1Engine`), the
marker is the one whose digit can change without changing what the symbol
demangles to, which is what a variant is.
"""
function _structor_variant(func)
    name = String(get(func, "name", ""))
    # A constructor template's instance is named with its arguments (`Box<int>`).
    bare = startswith(name, "~") ? name : String(first(split(name, '<'; limit = 2)))
    _is_ctor_or_dtor_cpp(String(get(func, "class", "")), bare) || return nothing
    haskey(func, "default_arguments") && return nothing
    sym = String(get(func, "mangled", ""))
    if startswith(name, "~")
        m = match(r"D([012])Ev$", sym)
        return m === nothing ? nothing : (:dtor, m.captures[1][1])
    end
    cands = collect(eachmatch(r"C([123])(?=[EIB])", sym))
    if length(cands) > 1
        spelled = _demangle(sym)
        cands = spelled === nothing ? empty(cands) : filter(cands) do c
            other = c.captures[1] == "1" ? "2" : "1"
            _demangle(sym[1:c.offset] * other * sym[c.offset + 2:end]) == spelled
        end
    end
    return length(cands) == 1 ? (:ctor, cands[1].captures[1][1]) : nothing
end

"""
    _has_virtual_base(class, dwarf_structs) -> Union{Bool,Nothing}

Whether `class` has a virtual base, its own or one a base of it has: the
classes whose base-object constructor and destructor take a VTT. `nothing`
when the metadata cannot say: no `struct_definitions` entry for the class, or
for a base on the way and no virtual base found elsewhere.
"""
function _has_virtual_base(class::AbstractString, dwarf_structs, seen = Set{String}())
    FG = JLCSIRGenerator.FunctionGen
    key = nothing
    for cand in FG._scope_suffixes(String(class))
        key = FG._fuzzy_struct_lookup(cand, dwarf_structs)
        key === nothing || break
    end
    key === nothing && return nothing
    key in seen && return false
    push!(seen, key)
    unknown = false
    for base in get(dwarf_structs[key], "base_classes", Any[])
        base isa AbstractDict || continue
        get(base, "virtual", false) == true && return true
        r = _has_virtual_base(replace(String(get(base, "type", "")), r"^(class|struct)\s+" => ""),
                              dwarf_structs, seen)
        r === true && return true
        r === nothing && (unknown = true)
    end
    return unknown ? nothing : false
end

"""
    _structor_parameters(func, kind) -> (declared, implicit)

A constructor's or destructor's metadata parameters, split: the ones the
declaration has (`this` and the written ones), and the implicit one a
base-object variant of a class with a virtual base takes after `this`, the
VTT. Metadata built since 2026-11-17 marks it `artificial`, and only a
base-object variant's row has one. Before that every variant of a member
shared the list of whichever definition the build read last, so in such
metadata the VTT is what a destructor's list holds after `this`, and in a
constructor's a `void**` named `vtt` there when the list is one longer than
the demangled name's.
"""
function _structor_parameters(func, kind::Symbol)
    params = collect(Any, get(func, "parameters", Any[]))
    marked = findall(p -> get(p, "artificial", false) == true, params)
    isempty(marked) || return (params[setdiff(eachindex(params), marked)], params[marked])
    # Unmarked: only a list that names its receiver and goes on past it.
    (length(params) >= 2 && get(params[1], "name", "") == "this") || return (params, Any[])
    kind === :dtor && return (params[1:1], params[2:end])
    (String(get(params[2], "name", "")) == "vtt" &&
     replace(String(get(params[2], "c_type", "")), r"\s+" => "") == "void**") || return (params, Any[])
    demangled = String(get(func, "demangled", ""))
    (open, _) = _param_list_paren(demangled)
    close = open == 0 ? 0 : _matching_paren(demangled, open)
    close == 0 && return (params, Any[])
    inner = strip(demangled[nextind(demangled, open):prevind(demangled, close)])
    written = isempty(inner) ? 0 : length(_split_depth0_commas(inner))
    length(params) - 1 == written + 1 || return (params, Any[])
    return (params[setdiff(eachindex(params), 2)], params[2:2])
end

"""
    _structor_bindings(functions, dwarf_structs) -> (skipped, refused)

Which symbol stands behind `<Class>_<Class>(this, …)` and
`<Class>_destroy_<Class>(this)`: the COMPLETE-object constructor (`C1`) and
destructor (`D1`), the ones `T x;` and `x.~T()` run. `skipped` is the set of
symbols not emitted because another variant of the same member is; `refused`
maps a symbol to why its wrapper is a refusal.

For a class with no virtual base, `C1` and `C2` (and `D1` and `D2`) are one
function, and clang often emits only the base-object one (an abstract class's
constructor, an inline destructor); either is bound, `C1`/`D1` when the
library has both. (An abstract class's constructor is refused afterwards, for
another reason: `_abstract_constructor_refusals!`.) For a class WITH a virtual base they are two: the
base-object variant takes a VTT after `this` and leaves the virtual base
alone, so a wrapper on it built half an object from a null VTT and crashed
(`VBottom_VBottom(p)`), and `<X>_destroy_<X>` was `(this, vtt)`. Until
2026-11-17 the two became one Julia method and `_dedup_method_chunks` kept
the last in the metadata's order, which was `C2` and `D2` for every class.
Such a class's base-object variant is never bound: with no complete-object
variant in the library the wrapper says so. Whether the class has a virtual
base is `_has_virtual_base`; where the metadata cannot say, a VTT in the
variant's own parameters does (`_structor_parameters`).

`D0` (deleting) is its own Julia function, `<X>_delete_<X>`, and never part
of the choice. A complete-object or deleting variant whose list still holds
a VTT is metadata from before each variant had its own list: refused, with
the rebuild that fixes it, since the thunk would be built from the same list.
"""
function _structor_bindings(functions, dwarf_structs)
    groups = Dict{Tuple{String,String,Symbol},Dict{Char,Any}}()
    for f in functions
        v = _structor_variant(f)
        v === nothing && continue
        g = get!(() -> Dict{Char,Any}(), groups,
                 (String(get(f, "class", "")), String(get(f, "demangled", "")), v[1]))
        get!(g, v[2], f)
    end
    skipped = Set{String}()
    refused = Dict{String,String}()
    virtual_base = Dict{String,Union{Bool,Nothing}}()      # asked once per class
    for ((cls, demangled, kind), g) in groups
        what = kind === :ctor ? "constructor" : "destructor"
        complete = get(g, '1', nothing)
        base = get(g, '2', nothing)
        vbase = get!(() -> _has_virtual_base(cls, dwarf_structs), virtual_base, cls)
        if complete !== nothing && base !== nothing
            push!(skipped, String(base["mangled"]))
        elseif base !== nothing &&
               (vbase === true || (vbase === nothing && !isempty(_structor_parameters(base, kind)[2])))
            refused[String(base["mangled"])] =
                "The library defines only the base-object $what of `$cls` (`$(base["mangled"])`), and `$cls` " *
                "has a virtual base: that variant takes a VTT and leaves the virtual base " *
                (kind === :ctor ? "unconstructed, so it cannot build" : "alive, so it cannot end") *
                " a whole object. The complete-object $what is not in the library (" *
                (kind === :ctor ? "an abstract class, or " : "") *
                "an inline $what nothing in the library runs on a whole object)."
        end
        vbase === false && continue
        for f in (complete, get(g, '0', nothing))
            (f === nothing || isempty(_structor_parameters(f, kind)[2])) && continue
            refused[String(f["mangled"])] =
                "The metadata lists a VTT among the parameters of `$demangled` (`$(f["mangled"])`), which " *
                "only the base-object $what takes: it predates per-variant parameter lists. Rebuild the " *
                "package (delete .replibuild_cache/project_hash) and wrap again."
        end
    end
    return (skipped, refused)
end

"The pure virtual members an object of class `cls` would still have (`record_abi`'s `pure_virtuals`): not empty for an abstract class."
function _pure_virtuals_left(cls::AbstractString, record_abi)::Vector{String}
    suffixes = JLCSIRGenerator.FunctionGen._scope_suffixes(cls)
    k = findfirst(c -> haskey(record_abi, c), suffixes)
    left = k === nothing ? nothing : get(record_abi[suffixes[k]], "pure_virtuals", nothing)
    return left isa AbstractVector ? String[String(x) for x in left] : String[]
end

"""
    _unbound_destructors(metadata) -> Union{Nothing,Dict{String,String}}

The destructors the build made no call through the vtable for, as symbol =>
reason (`default_arguments`' `destructors`). `nothing` for metadata from
before the build asked, which a rebuild answers.
"""
function _unbound_destructors(metadata)
    da = get(metadata, "default_arguments", nothing)
    rows = da isa AbstractDict ? get(da, "destructors", nothing) : nothing
    rows isa AbstractVector || return nothing
    return Dict{String,String}(String(r["symbol"]) => String(r["reason"]) for r in rows if r isa AbstractDict)
end

"""
    _abstract_destructor_refusals!(refused, functions, skipped, record_abi, unbound) -> Vector{String}

Refuse every destructor of an abstract class that would be called by its
symbol, adding to `refused` (symbol → reason); returns the classes, sorted.
`skipped` holds the ones a call through the vtable stands for, which are
right for every object.

No object is exactly of an abstract class, so the class's own destructor is
never the one to run: its `D0` (and `D1`, unoptimized) is a trap clang writes,
and its `D1` otherwise ends the base's part of the object alone.
"""
function _abstract_destructor_refusals!(refused::AbstractDict, functions, skipped, record_abi, unbound)
    classes = Set{String}()
    for f in functions
        v = _structor_variant(f)
        (v === nothing || v[1] !== :dtor) && continue
        m = String(get(f, "mangled", ""))
        (m in skipped || haskey(refused, m)) && continue
        cls = String(get(f, "class", ""))
        isempty(_pure_virtuals_left(cls, record_abi)) && continue
        why = unbound === nothing ? "This package was built before RepliBuild made that call: rebuild it (delete " *
                                    ".replibuild_cache/project_hash) and wrap again." :
              "The build could not make that call ($(get(unbound, m, "it was not asked for"))): end the object with the " *
              "library's own function for it, or through the wrapper of the class it is."
        refused[m] = "`$cls` is an abstract class, so the object is of a class derived from it, and only a call " *
                     "through its vtable ends it. `$cls`'s own destructor is a trap that ends the process, or ends a part " *
                     "of the object. " * why
        push!(classes, cls)
    end
    return sort!(collect(classes))
end

"""
    _abstract_constructor_refusals!(refused, functions, skipped, record_abi) -> Vector{String}

Refuse every constructor of an abstract class, adding to `refused` (symbol →
reason) what `_structor_bindings` left bindable; returns the classes, sorted.
A class is abstract here when the build recorded pure virtual member
functions an object of it would still have (`record_abi`'s `pure_virtuals`,
`Compiler._mark_abstract_records!`).

C++ builds no object of such a class except as the base of one that defines
those functions, and clang emits only its base-object constructor (`C2`).
Bound like any constructor, `Animal_Animal(p, 4)` left at `p` an object whose
vtable holds `__cxa_pure_virtual` in the pure slots: the first call of one,
through `Animal_name(p)` or from inside the library (`Animal::describe()`
calls `name()`), ends the process. Metadata without the key refuses nothing.
"""
function _abstract_constructor_refusals!(refused::AbstractDict, functions, skipped, record_abi)
    classes = Set{String}()
    for f in functions
        v = _structor_variant(f)
        (v === nothing || v[1] !== :ctor) && continue
        m = String(get(f, "mangled", ""))
        (m in skipped || haskey(refused, m)) && continue
        cls = String(get(f, "class", ""))
        left = _pure_virtuals_left(cls, record_abi)
        isempty(left) && continue
        refused[m] = "`$cls` is an abstract class: " * join(("`$x`" for x in first(left, 3)), ", ") *
            (length(left) > 3 ? " and $(length(left) - 3) more" : "") *
            (length(left) == 1 ? " is" : " are") * " pure virtual in it, so C++ builds no object of `$cls` except " *
            "as the base of a class that defines " * (length(left) == 1 ? "it" : "them") * ". This constructor, run " *
            "on storage of its own, would leave an object whose vtable ends the process when a pure virtual " *
            "is called. Construct a derived class, or call a function of the library that returns one."
        push!(classes, cls)
    end
    return sort!(collect(classes))
end

"The sentences a pure virtual member function's docstring carries after \"Wrapper for\"."
const _PURE_VIRTUAL_DOC = "\n\n**Pure virtual.** The class declares this function and defines no body for it: " *
    "the call goes through the vtable of the object `this` points at, to the override of that object's own class."

"The sentences a virtual member's docstring carries when the build's function makes its call (`virtual_dispatch`)."
const _VIRTUAL_DISPATCH_DOC = "\n\n**Virtual.** Called through the vtable of the object `this` points at, by a " *
    "function the build compiled for it, so the override of that object's own class runs."

"The sentences a virtual member's docstring carries when its thunk calls its symbol (`static_virtual_call`)."
const _STATIC_VIRTUAL_DOC = "\n\n**Virtual, called statically.** This calls this class's own version of the " *
    "function, not the override of the object's class: a call through the vtable does not carry this signature, " *
    "and the build compiled no function making it. Right when the object's class is this class; for an object " *
    "of a class that overrides the function, call that class's wrapper."

"""
    _report_vtable_methods(plan)

The wrap report's lines for the pure virtual member functions (the
metadata's `vtable_methods`, `Compiler._vtable_only_plan`): how many are
bound through the vtable, of which classes, and the ones passed over, by
reason. Nothing for metadata without the key or with nothing to report.
"""
function _report_vtable_methods(plan)
    plan isa AbstractDict || return
    show(xs) = join(first(xs, 8), ", ") * (length(xs) > 8 ? ", …" : "")
    bound = [r for r in get(plan, "bound", Any[]) if r isa AbstractDict]
    if !isempty(bound)
        classes = sort!(unique(String[String(r["class"]) for r in bound]))
        println("  wrap: $(length(bound)) pure virtual member function(s) of $(length(classes)) class(es) have no ",
                "symbol and are called through the object's vtable: ", show(classes))
    end
    by_reason = Dict{String,Vector{String}}()
    for r in get(plan, "skipped", Any[])
        r isa AbstractDict || continue
        push!(get!(() -> String[], by_reason, String(get(r, "reason", "?"))), String(get(r, "class", "?")))
    end
    for reason in sort!(collect(keys(by_reason)))
        println("  wrap: $(length(by_reason[reason])) pure virtual member function(s) passed over, $reason: ",
                show(sort!(unique(by_reason[reason]))))
    end
    return
end

"""
    _string_return_plan(c_ret, record_abi) -> nothing | (reader, dtor) | String

What a wrapper does with a `std::basic_string` its function returns by value,
built in the caller's buffer (`FunctionGen.returns_in_caller_buffer`):
`nothing` when the return is no `basic_string`; `(reader, dtor)` when it is read
into a `String` (`StdStrings.take_string!`): the `StdStrings.Reader` from the
layout the build recorded (`record_abi`'s `string_layout`) and the
complete-object destructor's symbol (`D1`, from the declared `D4`); else the
reason it keeps the stand-in, which the wrapper writes beside the call, naming
the type (the coverage tool attributes stand-ins by that text).

A string with an allocator of its own (no constructor recorded for it,
`_string_param_plan`) is ended by the function the build compiled for the type
(`own_types`, `end_symbol`) where there is one: its destructor is an inline
instantiation the library need not export under any name (clang calls the
base-object `D2` and emits no `D1`), where the standard string's is the C++
runtime's own symbol.
"""
function _string_return_plan(c_ret::AbstractString, record_abi; own_types = _NO_STRING_OWN)
    t = JLCSIRGenerator.FunctionGen._strip_top_cv(String(c_ret))
    key = nothing
    for cand in JLCSIRGenerator.FunctionGen._scope_suffixes(t)
        if startswith(cand, "basic_string<") && haskey(record_abi, cand)
            key = cand
            break
        end
    end
    key === nothing && return nothing
    layout = get(record_abi[key], "string_layout", nothing)
    layout === nothing &&
        return "std::string `$key` returned as its raw bytes: the metadata predates `string_layout`; " *
               "rebuild the package (delete .replibuild_cache/project_hash) to record the string's layout"
    r = StdStrings.string_reader(layout)
    r isa String && return "std::string `$key` returned as its raw bytes: $r"
    if haskey(layout, "constructor") && !(layout["constructor"] isa AbstractString)
        own = get(own_types, key, nothing)
        ender = own isa AbstractDict ? get(own, "end_symbol", nothing) : nothing
        ender isa AbstractString && return (r, String(ender))
    end
    d = get(layout, "destructor", nothing)
    d isa AbstractString ||
        return "std::string `$key` returned as its raw bytes: the DWARF declares no destructor for it"
    return (r, replace(String(d), r"D[24]Ev$" => "D1Ev"))
end

"""
    _string_member_reader(c_type, size, record_abi) -> StdStrings.Reader | nothing

How a member of C type `c_type`, held in its struct as `size` bytes, is read
as text: the reader for a `std::basic_string<char, …>` by value whose layout
the build recorded (`record_abi`'s `string_layout`) and `StdStrings` decodes.
`nothing` for anything else, which keeps its bytes: a pointer or a reference
to a string, an array of them, a wide string, a layout that is not
recognised, metadata from before the layout was recorded, a size that is not
the record's. The allocator does not matter here: the characters and their
count are read, nothing is built or ended.
"""
function _string_member_reader(c_type::AbstractString, size::Integer, record_abi)
    FG = JLCSIRGenerator.FunctionGen
    t = FG._strip_top_cv(String(c_type))
    occursin(r"[*&(\[]", FG._outside_template_args(t)) && return nothing
    for cand in FG._scope_suffixes(t)
        (startswith(cand, "basic_string<") && haskey(record_abi, cand)) || continue
        entry = record_abi[cand]
        entry isa AbstractDict || return nothing
        layout = get(entry, "string_layout", nothing)
        layout isa AbstractDict || return nothing
        FG._parse_num(get(entry, "byte_size", nothing)) == size || return nothing
        r = StdStrings.string_reader(layout)
        return r isa StdStrings.Reader ? r : nothing
    end
    return nothing
end

"""
    _text_members_chunk(struct_name, fields) -> String

The method that tells the runtime which fields of a wrapper struct are
`std::string` members and how each is read (`CxxObjects.text_members`):
`fields` is `(field name, reader)` per member. With it `o.<field>` on a held
object and `RepliBuild.member(p, :<field>)` through a pointer are a `String`,
read from the object where it is. The struct itself is unchanged: a copied
value still has the bytes.
"""
function _text_members_chunk(struct_name::AbstractString, fields)
    entries = join(("($(repr(Symbol(f))), $(_reader_literal(r)))" for (f, r) in fields), ", ")
    return "# std::string member(s) of $struct_name, read from the object where it is: `o.<member>` on an\n" *
           "# object Julia holds, `RepliBuild.member(p, :<member>)` through a pointer. A copied struct has the bytes.\n" *
           "RepliBuild.CxxObjects.text_members(::Core.Type{$struct_name}) = ($entries,)\n\n"
end

"""
The Julia type a `std::string` parameter takes: a string to build from, an
existing object's address, or the STL wrapper's own `CppString` (a
`[types] templates` entry's string, which `unsafe_convert`s to its object and
took the position while it was `::Any`).
"""
const _STD_STRING_PARAM = "Union{AbstractString, Ptr{Cvoid}, RepliBuild.STLWrappers.CppString}"

"""
    _string_param_plan(c_type, record_abi; own_types, own_skipped)
        -> nothing | (key, bytes, ctor, takes_allocator, dtor) | String

What a parameter of C type `c_type` does with a Julia string (2026-11-15).
`nothing` when it is not a `std::basic_string` taken by `const&` or by value
(`FunctionGen.string_param_key`): a pointer, a non-`const` reference (an
out-parameter the library writes to), anything else. A `Tuple` when the
wrapper builds the object (`StdStrings.string_arg`): the record's key, its
size, how it is constructed, and the complete-object destructor. It is
constructed by the complete-object constructor (`C1`, from the `C4` the build
recorded in `string_layout`, the one building from a `const char*` and a
length, `Compiler._string_constructor`), with whether it takes an allocator;
or, where the build found no image that exports that constructor
(`constructor_bound` is `false`: libc++ keeps it out of its ABI), by the
function the build compiled into the library for the type (the metadata's
`ownership`, `string_symbol`), with `nothing` in the allocator's place. A
`String` when it cannot, with the reason the wrapper writes beside the call:
metadata from before the constructor was recorded (rebuild), a wide string,
no such constructor or destructor declared, a constructor no image exports
and no function compiled in its place (the build's reason, `own_skipped`,
when it has one). The signature then keeps today's spelling.
"""
function _string_param_plan(c_type::AbstractString, record_abi; own_types = _NO_STRING_OWN,
                            own_skipped = _NO_STRING_OWN)
    FG = JLCSIRGenerator.FunctionGen
    key = FG.string_param_key(c_type, record_abi)
    key === nothing && return nothing
    facts = record_abi[key]
    layout = get(facts, "string_layout", nothing)
    layout === nothing &&
        return "std::string `$key` takes its byte stand-in: the metadata predates `string_layout`; " *
               "rebuild the package (delete .replibuild_cache/project_hash) to record the string's constructor"
    ct = get(layout, "char_type", nothing)
    ct == "char" || return "std::string `$key` takes its byte stand-in: its character type is " *
                          "`$(something(ct, "unknown"))`; only `char` strings are built from a Julia string"
    haskey(layout, "constructor") ||
        return "std::string `$key` takes its byte stand-in: the metadata predates the recorded constructor; " *
               "rebuild the package (delete .replibuild_cache/project_hash)"
    ctor = get(layout, "constructor", nothing)
    bytes = try FG._parse_byte_size(string(get(facts, "byte_size", "0"))) catch; 0 end
    if !(ctor isa AbstractString)
        # No constructor the wrapper could call by its symbol: a string with
        # an allocator of its own, whose constructor takes that allocator
        # (never a stand-in for it). The build compiled a function that
        # builds one, the allocator made by C++ (`OwnershipUnit.string_keys`),
        # and the row's own function ends it: neither needs a symbol the
        # library may not export.
        own = get(own_types, key, nothing)
        builder = own isa AbstractDict ? get(own, "string_symbol", nothing) : nothing
        ender = own isa AbstractDict ? get(own, "end_symbol", nothing) : nothing
        (builder isa AbstractString && ender isa AbstractString && bytes > 0) &&
            return (key, bytes, String(builder), nothing, String(ender))
        why = get(own_skipped, key, nothing)
        return "std::string `$key` takes its byte stand-in: the DWARF declares no constructor from a " *
               "`const char*` and a length for it" *
               (why === nothing ? "" : ", and the build could not compile a function that builds one: $why")
    end
    d = get(layout, "destructor", nothing)
    d isa AbstractString ||
        return "std::string `$key` takes its byte stand-in: the DWARF declares no destructor for it"
    bytes > 0 || return "std::string `$key` takes its byte stand-in: the metadata records no size for it"
    dtor = replace(String(d), r"D[24]Ev$" => "D1Ev")
    # No image the wrapper can reach exports the constructor (the build asked,
    # `Compiler._mark_string_constructors!`): the function the build compiled
    # into the library for the type builds one instead, or the reason it has
    # none is written beside the call.
    if get(layout, "constructor_bound", nothing) === false
        own = get(own_types, key, nothing)
        builder = own isa AbstractDict ? get(own, "string_symbol", nothing) : nothing
        builder isa AbstractString && return (key, bytes, String(builder), nothing, dtor)
        why = get(own_skipped, key, nothing)
        return "std::string `$key` takes its byte stand-in: neither the library nor the C++ runtime exports " *
               "its constructor `$(_complete_object_ctor(String(ctor)))`, and " *
               (why === nothing ? "this build compiled no function that builds one in its place" :
                                  "the build could not compile one in its place: $why")
    end
    return (key, bytes, _complete_object_ctor(String(ctor)), get(layout, "constructor_allocator", false) == true, dtor)
end

const _NO_STRING_OWN = Dict{String,Any}()

"""
    _demangled_signature(sym) -> Union{Nothing,Tuple{String,Vector{String},String}}

The demangled `sym` cut into what precedes its own parameter list (the
qualified name), the parameters as the demangler spells them, and what follows
the list (`const`, a ref-qualifier). `nothing` when it does not demangle or
has no parameter list.
"""
function _demangled_signature(sym::AbstractString)
    d = _demangle(sym)
    d === nothing && return nothing
    (open, _) = _param_list_paren(d)
    open == 0 && return nothing
    close = _matching_paren(d, open)
    close == 0 && return nothing
    inner = strip(d[nextind(d, open):prevind(d, close)])
    params = (isempty(inner) || inner == "void") ? String[] : _split_depth0_commas(inner)
    return (String(d[1:prevind(d, open)]), params, String(strip(d[nextind(d, close):end])))
end

# The class part of a demangled qualified name (`sk::Keep::hold` → `sk::Keep`,
# `ns::C::operator<` → `ns::C`), cut at the last `::` outside template
# arguments; `nothing` for a name with no scope.
function _demangled_scope(name::AbstractString)
    n = String(name)
    # An operator's own token may hold `<` or `>`: the scope ends before it.
    k = findfirst("::operator", n)
    k === nothing || (n = n[1:prevind(n, first(k))] * "::op")
    depth = 0
    start = firstindex(n)          # after a return type (a member template's), if any
    cut = 0
    for i in eachindex(n)
        c = n[i]
        if c in ('<', '(')
            depth += 1
        elseif c in ('>', ')')
            depth = max(0, depth - 1)
        elseif depth == 0 && c == ' '
            start = nextind(n, i)
            cut = 0
        elseif depth == 0 && c == ':' && i < lastindex(n) && n[nextind(n, i)] == ':'
            cut = i
        end
    end
    return cut <= start ? nothing : n[start:prevind(n, cut)]
end

"""
    _kept_string_positions(func, record_abi, cache) -> Set{Int}

The written parameters (1-based, the receiver not counted) where the function
keeps a reference to the `std::string` it is given, as C++ says it: its class
declares a DELETED twin, the same name, qualifiers and parameters but for
`T&&` or `const T&&` at a position where it takes `const T&`
(`void hold(const std::string&&) = delete;`), so a temporary does not compile
there. The rows are `record_abi[class]["methods"]` (constructors included),
whose `deleted` is the declaration's `DW_AT_deleted`.

Only that sign is read, never a name or what the class looks like. A free
function's deleted overload leaves nothing in the debug info, and a function
that keeps a view with no deleted twin says nothing: both are empty. A
default-argument entry point, a `new` row and a function standing for a
virtual member ask about the member they call (`default_arguments`,
`heap_constructor`, `virtual_dispatch`: `of`); their parameters are that
member's first ones. Only a `const T&` position can have such a twin: a
by-value one beside `T&&` is no overload pair C++ can call. `cache` holds
each class's deleted rows, demangled once.
"""
function _kept_string_positions(func, record_abi, cache::AbstractDict)
    target = String(get(func, "mangled", ""))
    for k in ("default_arguments", "heap_constructor", "virtual_dispatch")
        h = get(func, k, nothing)
        h isa AbstractDict && haskey(h, "of") && (target = String(h["of"]))
    end
    sig = _demangled_signature(target)
    sig === nothing && return Set{Int}()
    (name, params, quals) = sig
    scope = _demangled_scope(name)
    scope === nothing && return Set{Int}()
    key = nothing
    for cand in JLCSIRGenerator.FunctionGen._scope_suffixes(scope)
        e = get(record_abi, cand, nothing)
        if e isa AbstractDict && haskey(e, "methods")
            key = cand
            break
        end
    end
    key === nothing && return Set{Int}()
    deleted = get!(cache, key) do
        rows = Any[]
        for r in record_abi[key]["methods"]
            (r isa AbstractDict && get(r, "deleted", false) == true) || continue
            s = _demangled_signature(String(get(r, "symbol", "")))
            s === nothing || push!(rows, s)
        end
        rows
    end
    kept = Set{Int}()
    for (dname, dparams, dquals) in deleted
        (dname == name && dquals == quals && length(dparams) == length(params)) || continue
        marks = Int[]
        twin = true
        for (i, (p, q)) in enumerate(zip(params, dparams))
            p == q && continue
            base = endswith(p, " const&") ? p[1:end-length(" const&")] : nothing
            if base !== nothing && (q == base * " const&&" || q == base * "&&")
                push!(marks, i)
            else
                twin = false
                break
            end
        end
        twin && union!(kept, marks)
    end
    return kept
end

"""
    _string_setup_text(string_plans, params, param_names, kept_positions, string_makers,
                       module_name, julia_name; view) -> (setup, syms, addresses, kept)

The lines a Tier 2 body runs before the call for its `std::string`
parameters (`string_plans`, one entry per entry of `params`): a reason beside
the call where the plan is one; else `_rb_sN = StdStrings.string_arg(...)`,
whose address (`addresses[N]`) is the argument and which the `finally` ends.

Where the function keeps the string (`kept_positions`, written parameters
counted without the receiver, `_kept_string_positions`) the first line is
`StdStrings.kept_string(...)`, naming the module's maker; `kept` says one was
written. Where C++ takes the string BY VALUE the argument is wrapped in
`StdStrings.by_value`: a lasting string is copied there, as C++ copies a
named string, and is never lent to a callee that may move out of it. A
`const&` line is the argument as it is.

`view` is the class where the function makes or sets a view of characters
(`_view_keeping`): there every `const&` string is kept, and the check is
`StdStrings.kept_by_view`.

The parameter indices are found by walking `params` once into sets, never by
indexing a vector built beside `string_plans` (on Julia 1.13.4 an inference
change in the generator made such a lookup fail at an index the vector had).
Never inlined into the generator's loop, so its code is compiled by itself.
"""
@noinline function _string_setup_text(string_plans, params, param_names, kept_positions, string_makers,
                            module_name, julia_name; view::Union{Nothing,String} = nothing)
    kept_si = Set{Int}()
    if !isempty(kept_positions)
        written = 0
        for (pi, p) in enumerate(params)
            (String(get(p, "name", "")) != "this" && get(p, "artificial", false) != true) || continue
            written += 1
            written in kept_positions && push!(kept_si, pi)
        end
    end
    byvalue_si = Set{Int}()
    for (pi, p) in enumerate(params)
        c = strip(String(get(p, "c_type", "")))
        (!isempty(c) && !endswith(c, "&") && !occursin('*', c)) && push!(byvalue_si, pi)
    end
    setup = ""
    syms = String[]
    addresses = Pair{Int,String}[]
    kept = false
    for (si, splan) in enumerate(string_plans)
        if splan isa String
            setup *= "# $(splan)\n    "
        elseif splan isa Tuple
            viewed = view !== nothing && !(si in byvalue_si) && !(si in kept_si)
            if si in kept_si || viewed
                kept |= !viewed
                maker = get(string_makers, splan[1], nothing)
                maker_name = maker === nothing ? "std_string" : "$(module_name).$(maker.name)"
                setup *= "RepliBuild.StdStrings.$(viewed ? "kept_by_view" : "kept_string")($(param_names[si]), " *
                         "$(repr(julia_name)), $(repr(maker_name))$(viewed ? ", " * repr(replace(view, r"[\r\n]" => " ")) : ""))\n    "
            end
            sym = "_rb_s$(si)"
            push!(syms, sym)
            arg = si in byvalue_si ? "RepliBuild.StdStrings.by_value($(param_names[si]))" : param_names[si]
            setup *= splan[4] === nothing ?
                "$sym = RepliBuild.StdStrings.string_arg($arg, $(splan[2]), LIBRARY_PATH, " *
                "RepliBuild.StdStrings.Builder($(repr(splan[3]))), $(repr(splan[5])), $(repr(julia_name)))\n    " :
                "$sym = RepliBuild.StdStrings.string_arg($arg, $(splan[2]), LIBRARY_PATH, " *
                "$(repr(splan[3])), $(splan[4]), $(repr(splan[5])), $(repr(julia_name)))\n    "
            push!(addresses, si => "RepliBuild.StdStrings.address($sym)")
        end
    end
    return (setup, syms, addresses, kept)
end

"""
    _string_maker_plans(functions, record_abi; own_types, own_skipped, taken) -> Dict

The `std::string` types a module makes a lasting string of
(`StdStrings.StdString`), by `record_abi` key: `(name, plan, reader)`, the
maker function's name, the plan the wrapper builds a temporary with
(`_string_param_plan`) and how its characters are read. A type gets a maker
when a parameter of some function names it (by value or through any
reference or pointer), or a Julia function is given one to write (`given`: the
C++ types of what the library calls Julia functions with), and the module can
both build it from text and read it
back. The standard string's maker is `std_string`; another string type (an
allocator of its own) is `std_string_<its Julia name>`; a name in `taken` (a
function of the library) is passed over for `make_<name>`.
"""
function _string_maker_plans(functions, record_abi; own_types = _NO_STRING_OWN,
                             own_skipped = _NO_STRING_OWN, taken = Set{String}(), given = String[])
    FG = JLCSIRGenerator.FunctionGen
    keys_seen = Set{String}()
    for t in given, key in keys(record_abi)
        startswith(key, "basic_string<") && _names_written(t, key) && push!(keys_seen, String(key))
    end
    for f in functions
        for p in get(f, "parameters", Any[])
            # The type the parameter names, its declarators and qualifiers cut.
            c = replace(String(get(p, "c_type", "")), r"(?:\s*(?:\*|&|\bconst\b|\bvolatile\b))+\s*$" => "")
            c = FG._strip_top_cv(String(strip(c)))
            for cand in FG._scope_suffixes(c)
                if startswith(cand, "basic_string<") && haskey(record_abi, cand)
                    push!(keys_seen, cand)
                    break
                end
            end
        end
    end
    out = Dict{String,Any}()
    for key in sort!(collect(keys_seen))
        plan = _string_param_plan(key, record_abi; own_types, own_skipped)
        plan isa Tuple || continue
        layout = get(record_abi[key], "string_layout", nothing)
        layout isa AbstractDict || continue
        reader = StdStrings.string_reader(layout)
        reader isa StdStrings.Reader || continue
        standard = occursin(r"^basic_string<char, std::(?:__\w+::)?char_traits<char>, std::(?:__\w+::)?allocator<char> ?>$", key)
        name = standard ? "std_string" : "std_string_" * _sanitize_cpp_type_name(key)
        while name in taken
            name = "make_" * name
        end
        push!(taken, name)
        out[key] = (name = name, plan = plan, reader = reader, standard = standard)
    end
    return out
end

# Whether the C++ type `t` (a parameter of a virtual function, or a
# `std::function` with its call) names the standard library's `key` as something
# to write: by a pointer or a reference that is not `const`, in the DWARF's
# spelling or the demangler's.
_names_written(t::AbstractString, key::AbstractString) =
    any(eachmatch(r"\bstd::(?:__\w+::)?", t)) do m
        rest = SubString(t, m.offset + ncodeunits(m.match))
        startswith(rest, key) && !endswith(SubString(t, 1, prevind(t, m.offset)), "const ") &&
            occursin(r"^\s*(?:\*|&(?!&))", chopprefix(rest, key))
    end

"""
    _string_maker_chunk(maker, key) -> String

The function a module makes a lasting `std::string` with (`_string_maker_plans`).
The standard string's also names one that exists, by its address: another
type's allocator could hold something a new string would not have.
"""
function _string_maker_chunk(maker, key::AbstractString)
    (k, bytes, ctor, alloc, dtor) = maker.plan
    built = alloc === nothing ?
        "RepliBuild.StdStrings.Builder($(repr(ctor))), $(repr(dtor))" :
        "$(repr(ctor)), $(alloc), $(repr(dtor))"
    reader = _reader_literal(maker.reader)
    at = maker.standard ? """

        $(maker.name)(address::Ptr{Cvoid})

    The C++ `std::string` at `address`, which C++ owns: the one a Julia function was
    given to fill. Nothing is copied. Use it only while C++ has the string there.
    """ : ""
    at_method = maker.standard ? """
    $(maker.name)(address::Ptr{Cvoid}) =
        RepliBuild.StdStrings.existing(address, LIBRARY_PATH, $built, $reader)
    """ : ""
    return """
    \"\"\"
        $(maker.name)(text) -> RepliBuild.StdStrings.StdString

    A C++ `std::$key` holding a copy of `text`, which lasts until Julia collects it or
    `RepliBuild.release!(s)` ends it. Pass it where a function keeps a reference to
    the string it is given; it is passed as the object itself (copied only where a
    function takes a `std::string` by value), and reads what C++ writes into it.
    `String(s)` copies its text out, `s[] = text` replaces it and `append!(s, text)` adds
    to it.
    $(at)\"\"\"
    $(maker.name)(text::AbstractString) =
        RepliBuild.StdStrings.lasting(text, $bytes, LIBRARY_PATH, $built, $reader)
    $at_method
    """
end

"""
    _view_param_plan(c_type, ctype, structs, record_abi; own_views, bound) -> nothing | NamedTuple

What a parameter of C type `c_type` does with a Julia string where C++ takes
a view of characters (`std::string_view`, a library's own) by value or by
`const&`: `(key, size, symbol, byref)` when the build's compiler said the type
is one and compiled the function that builds it (the metadata's `ownership`,
`views`, filed under `FunctionGen.text_view_key`), `nothing` otherwise, which
leaves the position as it was. The name only nominates a type; the entry is
the compiler's answer.

By value the wrapper passes a value of the position's own Julia type `ctype`,
read from the bytes the library built (`StdStrings.view_value`), so that type
has to be a struct this module emits (`bound`); by reference it passes the
address of those bytes (`view_pointer`), and needs no type at all.
"""
function _view_param_plan(c_type::AbstractString, ctype::AbstractString, structs, record_abi;
                          own_views = _NO_STRING_OWN, bound = _ -> false)
    isempty(own_views) && return nothing
    key = JLCSIRGenerator.FunctionGen.text_view_key(c_type, structs, record_abi)
    key === nothing && return nothing
    view = get(own_views, key, nothing)
    view isa AbstractDict || return nothing
    sym = get(view, "symbol", nothing)
    size = get(view, "size", nothing)
    (sym isa AbstractString && size isa Integer && size > 0) || return nothing
    byref = endswith(strip(String(c_type)), "&")
    if !byref
        # A struct of this module with the record's layout, of the size the
        # compiler gave the type: a placeholder has no bytes to be.
        t = String(ctype)
        (occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", t) && !(t in _INTEGER_CTYPES) && t != "Any" && bound(t)) || return nothing
        def = get(structs, key, nothing)
        (def isa AbstractDict && JLCSIRGenerator.FunctionGen._parse_num(get(def, "byte_size", nothing)) == size) || return nothing
    end
    return (key = String(key), size = Int(size), symbol = String(sym), byref = byref)
end

"""
The Julia type a position takes once it also takes a string for a view of
characters (`_view_param_plan`): what it took, or a string. `Any` stays `Any`.
The function loop and the overload prediction both spell it through this.
"""
_view_param_spelling(spelled::AbstractString) =
    spelled == "Any" ? "Any" : "Union{AbstractString, $(spelled)}"

"""
    _array_plan(c_type, own_arrays, structs; value_struct, given) -> nothing | NamedTuple | String

What the build's compiler said about the array a parameter or return of C type
`c_type` names by value or by reference (`FunctionGen.array_key`: a
`std::vector`), as a wrapper acts on it. The name only nominated the type; the
metadata's `ownership`, `arrays` entry is the compiler's answer.

`nothing` when it names none, or the metadata has no entry for it (built
before arrays were asked about, a graph library, a type the compiler said is
no contiguous array: `std::vector<bool>`): the wrapper then does what it did.
A `NamedTuple` when a Julia vector crosses there: `kind`, the ownership kind
(its size, the function that ends one); `jtype`, the Julia type the elements
are passed and returned as (`Vector{Int32}`, `Vector{Vector{Point64}}`,
`Vector{String}`); `vector`, what a Julia vector given there is at a position
an overload set disagrees on (`AbstractVector{Point64}`); whether one can be
built from elements (`builds`); and what `CxxArrays.Shape` is made of. A
`String` when the compiler described an array the wrapper does not carry,
with why: elements that are not plain data, a class element this module emits
no plain struct for, `long double`, an alignment above 16, a view, a
convention this runtime does not serve.

A class element is taken only as a struct of this module (`value_struct`)
whose DWARF size is the size the compiler stated for the element: the Julia
struct is the C layout, and a `Vector` of it is the elements' bytes. An element
that is a `std::complex` (`_complex_julia_type`) also takes Julia's numbers
(`numbers`, what `vector` is of them). Where the module has no struct for that
element, a plan with `given = true` has the Julia type as the element itself, and
says so (`given_only`): it is for what a function is given, and nothing is read into it.
"""
function _array_plan(c_type::AbstractString, own_arrays, structs; value_struct = _ -> false, enum_name = (_, _) -> nothing,
                     given::Bool = false)
    isempty(own_arrays) && return nothing
    key = JLCSIRGenerator.FunctionGen.array_key(String(c_type))
    key === nothing && return nothing
    a = get(own_arrays, key, nothing)
    a isa AbstractDict || return nothing
    return _array_plan_of(key, a, structs; value_struct, enum_name, given)
end

# `_array_plan` of the entry `a`, filed under `key`: a parameter's or a return's,
# or that of an array inside a container (`_container_part`). `enum_name(type, size)`
# is the enum this module emits for an element that is one, whose value an element
# then is; with none it is the enum's integer.
function _array_plan_of(key::AbstractString, a::AbstractDict, structs; value_struct = _ -> false, enum_name = (_, _) -> nothing,
                        given::Bool = false)
    kind = _kind_from_facts(key, a)
    kind === nothing && return nothing
    no(why) = "C++ `$(replace(key, r"[\r\n]" => " "))` takes no Julia vector and is not read into one: $why"
    version = Int(get(a, "version", 0))
    version in CxxArrays.SERVED ||
        return no("the library was built by a RepliBuild whose functions for it follow convention $version, and " *
                  "this one serves $(first(CxxArrays.SERVED)) to $(last(CxxArrays.SERVED)). Run RepliBuild.build again")
    (kind.size > 0 && kind.align <= 16) ||
        return no("an object of $(kind.size) byte(s) aligned to $(kind.align) is not one the wrapper holds")
    get(a, "view", false) == true &&
        return no("it is a view of elements it does not own, and a wrapper builds none from a Julia vector yet")
    depth = Int(get(a, "depth", 0))
    strides = Int[Int(x) for x in get(a, "strides", Any[])]
    leaf = get(a, "leaf", nothing)
    (depth >= 1 && length(strides) == depth - 1 && leaf isa AbstractDict) || return nothing
    (lsize, lalign, lkind) = (Int(get(leaf, "size", 0)), Int(get(leaf, "align", 0)), Int(get(leaf, "kind", 15)))
    ltype = get(leaf, "type", nothing)
    shown = ltype isa AbstractString ? "`$(replace(String(ltype), r"[\r\n`]" => " "))`" : "an element type"
    get(a, "plain", false) == true ||
        return no("its elements ($shown) are not plain data: C++ will not copy one by its bytes")
    (lsize > 0 && lalign <= 16) ||
        return no("its elements ($shown) are aligned to $lalign bytes, beyond what a Julia vector's memory is")
    text = get(a, "text", false) == true
    elem = nothing
    number = lkind == 12 ? _complex_julia_type(ltype, lsize) : nothing
    # ...or views of characters, which Julia strings are taken for (`TextsCpp.jl`).
    views = lkind == 12 ? _views_of(leaf) : nothing
    given_only = false
    if text
        depth >= 2 || return no("it is text, which has rules of its own")
        (lkind == 13 && lsize == 1) || return nothing
        elem = "String"
    elseif lkind == 12 && get(leaf, "fixed", nothing) isa AbstractDict
        # The compiler says the element is a fixed array (`std::array<double,
        # 2>`): N elements of one type and nothing else, whose Julia value is
        # an `NTuple` (`_fixed_julia_type`).
        found = _fixed_julia_type(leaf["fixed"], lsize, structs, value_struct)
        found isa Tuple || return no("its elements ($shown) are " * found)
        elem = found[1]
    elseif lkind == 12
        # A name that nominates a fixed array (`array<…>`) the build did not
        # ask about (metadata from before fixed arrays) is matched as it
        # always was, so that a wrap of that metadata is what it was: the
        # same element would be a tuple after a rebuild.
        fold = !(ltype isa AbstractString && occursin(r"\barray<", ltype) && !haskey(leaf, "fixed"))
        found = _array_leaf_struct(ltype, lsize, structs, value_struct; fold)
        found isa Tuple || views === nothing || (found = ("NTuple{$lsize, UInt8}",))
        given_only = !(found isa Tuple) && given && number !== nothing
        (found isa Tuple || given_only) || return no(found)
        elem = given_only ? number : found[1]
    elseif lkind == 5
        lsize == sizeof(Ptr{Cvoid}) || return nothing
        elem = "Ptr{Cvoid}"
    else
        elem = lkind in (8, 9) ? enum_name(ltype, lsize) : nothing
        elem === nothing && (elem = CxxFunctions._scalar(lkind, lsize))
        elem === nothing &&
            return no("its elements ($shown) are $(lkind == 4 ? "a $lsize-byte floating-point value" :
                                                   lkind in (2, 3, 8, 9) ? "a $lsize-byte integer" :
                                                                           "of a kind no Julia vector holds"), " *
                      "which a Julia vector has no element type for")
    end
    levels = text ? depth - 1 : depth
    jtype = String(elem)
    for _ in 1:levels
        jtype = "Vector{$jtype}"
    end
    nested(v) = foldl((w, l) -> l == levels ? "AbstractVector{$w}" : "<:AbstractVector{$w}", 1:levels; init = v)
    vector = nested(text ? "<:AbstractString" : String(elem))
    # Of an enum's integers too, where the element is the enum: what a strict
    # position took before (`_array_strict`).
    integer = lkind in (8, 9) ? CxxFunctions._scalar(lkind, lsize) : nothing
    integers = integer === nothing || integer == elem ? nothing : nested(String(integer))
    # ...and of Julia's complex numbers, where it is the wrapper's struct of one.
    # (Or Julia strings, where its elements are views of characters.)
    numbers = views !== nothing ? nested("<:AbstractString") : number === nothing || number == elem ? nothing : nested(number)
    return (key = String(key), kind = kind, jtype = jtype, vector = vector, integers = integers, numbers = numbers,
            given_only = given_only, views = views, elem = String(elem), depth = depth,
            strides = strides, text = text, leaf_size = lsize, builds = get(a, "builds", false) == true,
            version = version, make_symbol = String(get(a, "make_symbol", "")),
            data_symbol = String(get(a, "data_symbol", "")))
end

"""
    _same_type_spelling(t) -> String

A C++ type's name with what two writers of one name differ in made equal: the
spaces (a demangler writes `A<B<int> >` or `A<B<int>>`, the DWARF one of them)
and the case of an integer literal's suffix (the demangler writes
`std::array<double, 2ul>`, clang's debug information `array<double, 2UL>`). The
suffix's letters are kept: `2u` and `2` are other template arguments.
"""
_same_type_spelling(t::AbstractString) =
    replace(replace(String(t), r"\s+" => ""), r"(?<![\w.])(\d+)([uUlL]+)\b" => s -> lowercase(s))

# The struct of this module an array's class element is: the record the
# compiler's name for the element (`Clipper2Lib::Point<long>`) is filed under,
# of the size the compiler stated, emitted as a plain struct. A `Tuple` of its
# Julia name, or why there is none. `fold = false` matches spaces alone, as
# the lookup did before `_same_type_spelling`.
function _array_leaf_struct(ltype, lsize::Int, structs, value_struct; fold::Bool = true)
    ltype isa AbstractString ||
        return "the name of its element type could not be read from the library"
    FG = JLCSIRGenerator.FunctionGen
    name = String(ltype)
    shown = replace(name, r"[\r\n`]" => " ")
    same(t) = fold ? _same_type_spelling(t) : replace(String(t), r"\s+" => "")
    for cand in FG._scope_suffixes(name)
        key = haskey(structs, cand) ? String(cand) : nothing
        if key === nothing
            # The same name as the debug information writes it
            # (`_same_type_spelling`).
            want = same(cand)
            hits = sort!(String[String(k) for k in keys(structs) if same(k) == want])
            isempty(hits) || (key = first(hits))
        end
        key === nothing && continue
        def = structs[key]
        def isa AbstractDict || continue
        get(def, "conflict", false) == true &&
            return "several types of this library are named `$key`, and its element type `$shown` is one of them"
        FG._parse_num(get(def, "byte_size", nothing)) == lsize ||
            return "its element type `$shown` is $lsize byte(s) to the compiler and not to the library's debug information"
        jn = _sanitize_cpp_type_name(key)
        value_struct(jn) ||
            return "the wrapper has no plain struct for its element type `$shown`"
        return (String(jn),)
    end
    # Not matched as it always was (`fold = false`), and there under the
    # debug information's spelling: the build that wrote the metadata did not
    # ask about this element, and a rebuild does.
    if !fold
        found = _array_leaf_struct(ltype, lsize, structs, value_struct; fold = true)
        found isa Tuple &&
            return "its element type `$shown` is laid out as `$(found[1])` under the debug information's spelling, " *
                   "and the library was built before RepliBuild asked what that type is. Run RepliBuild.build again"
    end
    return "the wrapper has no struct for its element type `$shown`: " *
           (startswith(name, "std::") ?
            "the build keeps the layout of a standard-library type only where a function takes or returns one by value" :
            "no record of the library's debug information is named so (the definition is not there, or it spells " *
            "the name another way: `const` and pointers inside template arguments are written differently)")
end

"""
    _fixed_julia_type(fixed, size, structs, value_struct) -> Tuple{String} | String

The Julia type of a fixed array the build's compiler described (the
metadata's `fixed` entry: `counts`, outermost first, and `elem`, the last
level's element), as wrapper text: an `NTuple` per level around the element
(`NTuple{3, NTuple{3, Cdouble}}` for `std::array<std::array<double, 3>, 3>`).
The element is a scalar of its size and kind (an enum's integer, as a vector's
element is), `Bool`, `Ptr{Cvoid}`, or a plain struct of this module of the
compiler's size (`_array_leaf_struct`). A `Tuple` of the text, or why there is
none. `size` is the whole array's, as the compiler stated it, and has to be
the tuple's: the array is its elements and nothing else.
"""
function _fixed_julia_type(fixed::AbstractDict, size::Int, structs, value_struct)
    counts = Int[Int(c) for c in get(fixed, "counts", Any[])]
    e = get(fixed, "elem", nothing)
    (!isempty(counts) && all(>=(1), counts) && e isa AbstractDict) || return "a fixed array the metadata does not describe"
    (esize, ealign, ekind) = (Int(get(e, "size", 0)), Int(get(e, "align", 0)), Int(get(e, "kind", 15)))
    etype = get(e, "type", nothing)
    eshown = etype isa AbstractString ? "`$(replace(String(etype), r"[\r\n`]" => " "))`" : "an element type"
    (esize > 0 && ealign <= 16) ||
        return "fixed arrays of $eshown, aligned to $ealign bytes, beyond what a Julia tuple's memory is"
    esize * prod(counts) == size ||
        return "fixed arrays the compiler says are $size byte(s), not $(prod(counts)) of $eshown"
    elem = nothing
    if ekind == 12
        found = _array_leaf_struct(etype, esize, structs, value_struct)
        found isa Tuple || return "fixed arrays, and " * found
        elem = found[1]
    elseif ekind == 5
        esize == sizeof(Ptr{Cvoid}) || return "fixed arrays of pointers of $esize byte(s)"
        elem = "Ptr{Cvoid}"
    else
        elem = CxxFunctions._scalar(ekind, esize)
        elem === nothing &&
            return "fixed arrays of $eshown, $(ekind == 4 ? "a $esize-byte floating-point value" :
                                             ekind in (2, 3, 8, 9) ? "a $esize-byte integer" : "of a kind no Julia tuple holds"), " *
                   "which a Julia tuple has no element type for"
    end
    jtype = String(elem)
    for n in reverse(counts)
        jtype = "NTuple{$n, $jtype}"
    end
    return (jtype,)
end

"""
    _fixed_type_plan(key, own_fixed, structs; value_struct) -> nothing | NamedTuple | String

What the build's compiler said about the fixed array filed under `key`
(`FunctionGen.fixed_array_key`: a `std::array`), as a wrapper acts on it: the
metadata's `ownership`, `fixed_arrays` entry. `nothing` where there is none
(metadata built before fixed arrays were asked about, a graph library, a type
the compiler said is no fixed array): the wrapper does what it did. A
`NamedTuple` when a Julia tuple goes there: `key`, `jtype`, the tuple type
(`_fixed_julia_type`: `NTuple{2, Cdouble}`), and `count`, the number of its
outermost elements. A `String` when the compiler described one the wrapper does
not carry, with why.
"""
function _fixed_type_plan(key::AbstractString, own_fixed, structs; value_struct = _ -> false)
    f = get(own_fixed, key, nothing)
    f isa AbstractDict || return nothing
    shown = replace(String(key), r"[\r\n`]" => " ")
    version = Int(get(f, "version", 0))
    version == OwnershipUnit.FIXED_VERSION ||
        return "C++ `$shown` takes no Julia tuple: the library was built by a RepliBuild whose description of it " *
               "follows convention $version, and this one reads $(OwnershipUnit.FIXED_VERSION). Run RepliBuild.build again"
    found = _fixed_julia_type(f, Int(get(f, "size", 0)), structs, value_struct)
    found isa Tuple || return "C++ `$shown` takes no Julia tuple: it is " * found
    return (key = String(key), jtype = found[1], count = Int(first(get(f, "counts", Any[0]))))
end

"""
    _fixed_param_spelling(spelled, plan, strict) -> String

The Julia type a parameter that is a fixed array (`_fixed_type_plan`) takes:
what it took (`spelled`), a tuple of as many elements, or a `Ref` of one. By
value, by `const&`, by `&&` and by a reference the function writes, alike, so
that two overloads that differ only there are one Julia signature, as they
were. Where an overload set has another fixed array of as many elements at the
position (`strict`, `_fixed_overload_positions`), the tuple and the `Ref` are
of exactly the element type, which tells the two apart. `Any` stays `Any`. The
function loop and the overload prediction both spell it through this. A
`std::complex` parameter goes the same way (`_complex_param_spelling`), and so does a
`std::pair` or a `std::tuple` (`_tuple_param_spelling`).
"""
_fixed_param_spelling(spelled::AbstractString, plan, strict::Bool) =
    hasproperty(plan, :complex) ? _complex_param_spelling(spelled, plan, strict) :
    _is_tuple_plan(plan) ? _tuple_param_spelling(spelled, plan) :
    strict ? "Union{$(plan.jtype), Base.RefValue{$(plan.jtype)}, $(spelled)}" :
    spelled == "Any" ? "Any" :
    "Union{NTuple{$(plan.count), Any}, Base.RefValue{<:NTuple{$(plan.count), Any}}, $(spelled)}"

"""
    _fixed_overload_positions(functions, fixed_at) -> Dict{String,Set{Int}}

For each mangled symbol, the positions in `func["parameters"]` where another
C++ function of the same Julia name and as many parameters takes a fixed array
of as many elements and of another Julia tuple type (`fixed_at(c_type)`
answers `nothing` or `(count, tuple type)`): `f(std::array<int, 4>)` beside
`f(std::array<double, 4>)`. A tuple of four goes to both, so there each takes
its own exact type (`_fixed_param_spelling`'s `strict`). A receiver the
metadata lists is not counted.
"""
function _fixed_overload_positions(functions, fixed_at)
    Taken = Union{Nothing,Tuple{Int,String}}
    groups = Dict{Tuple{String,Int},Vector{Tuple{String,Int,Vector{Taken}}}}()
    for func in functions
        get(func, "is_vararg", false) == true && continue
        raw = get(func, "parameters", Any[])
        func_name = String(get(func, "name", ""))
        mangled = String(get(func, "mangled", func_name))
        class_name = String(get(func, "class", ""))
        jname = get(func, "is_method", false) == true && !isempty(class_name) ? "$(class_name)_$(func_name)" : func_name
        jname = _julia_function_name(jname, mangled)
        skip = (!isempty(raw) && get(raw[1], "name", "") == "this") ? 1 : 0
        taken = Taken[fixed_at(String(get(p, "c_type", ""))) for p in raw[skip+1:end]]
        push!(get!(() -> Tuple{String,Int,Vector{Taken}}[], groups, (jname, length(taken))), (mangled, skip, taken))
    end
    out = Dict{String,Set{Int}}()
    for key in sort!(collect(keys(groups)))
        members = groups[key]
        length(unique(first.(members))) >= 2 || continue
        for j in 1:key[2], (mangled, skip, taken) in members
            t = taken[j]
            t === nothing && continue
            any(m -> m[1] != mangled && m[3][j] !== nothing && m[3][j][1] == t[1] && m[3][j][2] != t[2], members) &&
                push!(get!(() -> Set{Int}(), out, mangled), j + skip)
        end
    end
    return out
end

# The fixed arrays the build described: those a function names (`fixed_arrays`) and those
# only a member is (`members`, `how` is `fixed`), where the struct filed under the name
# is the type the member was read as (the scope, where both state one).
function _fixed_with_members(own_fixed, own_members, structs)
    out = Dict{String,Any}(String(k) => v for (k, v) in own_fixed)
    for (k, e) in get(own_members, "types", Dict{String,Any}())
        (e isa AbstractDict && get(e, "how", "") == "fixed" && !haskey(out, k)) || continue
        (a, b) = (get(e, "scope", nothing), get(get(structs, k, Dict{String,Any}()), "scope", nothing))
        (a isa AbstractString && b isa AbstractString && a != b) || (out[String(k)] = e)
    end
    return out
end

"""
    _fixed_convert_chunk(text, structs, own_fixed, value_struct) -> String

Two `Base.convert`s per struct this module emits for a type the build's
compiler said is a fixed array (the metadata's `fixed_arrays`, matched to the
struct's key by `_same_type_spelling`): from the struct to the tuple whose
bytes it is, and from exactly that tuple back (`Base.reinterpret`; the
compiler said the array is those elements and nothing else, and the struct
is the C layout). So a value of the struct (`<name>_struct`, a member) goes
where the tuple is taken, as the element of a vector included, and a
`Vector` of the struct a function rewrites takes back what it wrote, which
the wrapper reads as tuples (`CxxArrays._write_back!` converts the result to
the vector's own type). A third line says which tuple the struct is
(`CxxArrays.twin`), for a member written from one. Empty where there is none, which
leaves every other wrapper's text as it was.
"""
function _fixed_convert_chunk(text::AbstractString, structs, own_fixed, value_struct)
    isempty(own_fixed) && return ""
    by_spelling = Dict{String,String}()
    for k in sort!(collect(String, keys(own_fixed)))
        by_spelling[_same_type_spelling(k)] = String(k)
    end
    lines = String[]
    for key in sort!(collect(String, keys(structs)))
        fk = get(by_spelling, _same_type_spelling(key), nothing)
        fk === nothing && continue
        jn = _sanitize_cpp_type_name(key)
        (value_struct(jn) && occursin(Regex("\\nstruct $(jn)\\n"), "\n" * text)) || continue
        plan = _fixed_type_plan(fk, own_fixed, structs; value_struct)
        plan isa NamedTuple || continue
        JLCSIRGenerator.FunctionGen._parse_num(get(structs[key], "byte_size", nothing)) == Int(get(own_fixed[fk], "size", -1)) ||
            continue
        push!(lines, "Base.convert(::Type{$(plan.jtype)}, x::$(jn)) = Base.reinterpret($(plan.jtype), x)")
        push!(lines, "Base.convert(::Type{$(jn)}, x::$(plan.jtype)) = Base.reinterpret($(jn), x)")
        push!(lines, "RepliBuild.CxxArrays.twin(::Type{$(jn)}) = $(plan.jtype)")
    end
    isempty(lines) && return ""
    return "\n# A C++ fixed array's struct is the bytes of a tuple (the build's compiler says so):\n" *
           "# it goes where the tuple is taken, and the tuple where the struct is.\n" * join(unique(lines), "\n") * "\n"
end

"""
    _list_plan(c_type, ctype, own_lists, own_types, structs; own_elements, own_skipped, value_struct, bound, owners)
        -> nothing | NamedTuple | String

What a parameter of C type `c_type`, whose ccall type is `ctype`, does with a
Julia vector or tuple where C++ takes a list of initial values
(`FunctionGen.list_key`: a `std::initializer_list`) by value, by `const&` or by
`&&`. The name only nominated the type; the metadata's `ownership`, `lists`
entry is the compiler's answer.

`nothing` when it names none, or the metadata says nothing of it (built before
lists were asked about, a type the compiler said is no such list), or, by value,
the wrapper has no struct of the list's size to pass one as: the position is
what it was. A `NamedTuple` when the elements cross: `elem`, the Julia type one
crosses as (`Cint`, `Point`, `String`, the bytes or struct a held object is
kept as); `kind`, the element's ownership kind where each is an object that is
built and ended, else `nothing`; `text_symbol`, the function that builds a
string element; `inner`, the plan of the list each element is, else `nothing`;
`vector` and `tuple`, what a Julia vector and tuple of exactly
that element are (`_list_overload_positions`); and what `CxxArrays.List` is made
of. A `String` when the wrapper does not carry it, with why.

The elements are plain data, whose values are the block C++ reads (a scalar, a
pointer, a struct of this module of the compiler's size, as a vector's element
is found); strings, built by the function the build compiled for the string
type; lists themselves, each planned as this one is (`elem` is then `Vector{…}`
of the inner one's); a `std::complex` of `double` or `float`, which is Julia's
`ComplexF64` or `ComplexF32` in memory; or objects of a type the build
described in `types`, or in `own_elements` (the metadata's `elements`, the
classes only a list holds), each a copy. That entry is found by the element's name, and taken only where its size, alignment
and what the compiler said of copying and ending one are what it says of the
list's element.
"""
function _list_plan(c_type::AbstractString, ctype::AbstractString, own_lists, own_types, structs;
                    own_elements = _NO_STRING_OWN, own_skipped = _NO_STRING_OWN, value_struct = _ -> false,
                    bound = _ -> false, owners = _ -> String[], containers = nothing)
    FG = JLCSIRGenerator.FunctionGen
    key = FG.list_key(String(c_type))
    (key !== nothing && FG.array_position(String(c_type)) in (:value, :const_ref, :rvalue_ref)) || return nothing
    no(why) = "C++ `$(replace(key, r"[\r\n]" => " "))` takes no Julia vector or tuple: $why"
    l = get(own_lists, key, nothing)
    if !(l isa AbstractDict)
        why = get(own_skipped, key, nothing)
        return why === nothing || why == OwnershipUnit.NOT_A_LIST ? nothing : 
               no(something(_unnameable(why), "the build could not ask its compiler about it: $why"))
    end
    version = Int(get(l, "version", 0))
    version in CxxArrays.LIST_SERVED ||
        return no("the library was built by a RepliBuild whose function for it follows convention $version, and this " *
                  "one serves $(first(CxxArrays.LIST_SERVED)) to $(last(CxxArrays.LIST_SERVED)). Run RepliBuild.build again")
    size = Int(get(l, "size", 0))
    m = match(r"_(\d+)$", String(get(l, "symbol", "")))
    e = get(l, "elem", nothing)
    (m !== nothing && size > 0 && e isa AbstractDict) || return nothing
    if FG.array_position(String(c_type)) === :value
        # A struct of this module with the list's layout, of the compiler's
        # size: a placeholder has no bytes to be.
        t = String(ctype)
        def = get(structs, key, nothing)
        (occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", t) && t != "Any" && bound(t) && def isa AbstractDict &&
         FG._parse_num(get(def, "byte_size", nothing)) == size) || return nothing
    end
    (esize, ealign, ekind) = (Int(get(e, "size", 0)), Int(get(e, "align", 0)), Int(get(e, "kind", 15)))
    etype = get(e, "type", nothing)
    shown = etype isa AbstractString ? "`$(replace(String(etype), r"[\r\n`]" => " "))`" : "an element type"
    is(k) = get(e, k, false) == true
    # (A view of characters is two words with a `begin()` too.)
    if is("list") && _views_of(e) === nothing
        inner = nothing
        skipped = nothing
        for name in (etype, FG.list_element(key))
            name isa AbstractString || continue
            for cand in FG._scope_suffixes(String(name))
                skipped === nothing && (skipped = get(own_skipped, cand, nothing))
            end
            for k in sort!(collect(String, keys(own_lists))), cand in FG._scope_suffixes(String(name))
                _same_type_spelling(k) == _same_type_spelling(cand) || continue
                inner = _list_plan("const $k&", "", own_lists, own_types, structs; own_elements, own_skipped, value_struct,
                                   bound, owners, containers)
                break
            end
            inner === nothing || break
        end
        inner === nothing &&
            return no("its elements ($shown) are lists of initial values, which the build did not describe" *
                      (skipped === nothing ? "" : ": $skipped"))
        inner isa String && return no("its elements are lists a wrapper does not make. " * inner)
        inner.size == esize || return nothing
        one = "Union{$(inner.vector), $(inner.tuple)}"
        return (key = String(key), id = parse(Int, m.captures[1]), size = size, elem = "Vector{$(inner.elem)}", elem_size = esize,
                kind = nothing, inner = inner, text_symbol = "", vector = "AbstractVector{<:$one}", tuple = "Tuple{Vararg{$one}}",
                version = version, symbol = String(l["symbol"]), byref = FG.array_position(String(c_type)) !== :value)
    end
    (esize > 0 && ealign <= 16) ||
        return no("its elements ($shown) are aligned to $ealign bytes, beyond what a Julia vector's memory is")
    kind = nothing
    text_symbol = ""
    # (Asked of plain data too: a class may delete its copy constructor and be
    # trivially copyable by its assignment.)
    # A pair or a tuple the wrapper builds from a Julia one (`_container_plan`):
    # moved into the block, so it need not be one C++ can copy.
    tkey = containers === nothing ? nothing : FG.list_tuple_element(key)
    pair_plan = tkey === nothing ? nothing : _container_plan(tkey, containers)
    if pair_plan isa NamedTuple && pair_plan.builds && pair_plan.kind.size == esize && pair_plan.kind.align == ealign
        return (key = String(key), id = parse(Int, m.captures[1]), size = size, elem = pair_plan.jtype, elem_size = esize,
                kind = pair_plan.kind, inner = nothing, text_symbol = "", vector = "AbstractVector{$(_of(pair_plan.vector))}",
                tuple = "Tuple{Vararg{$(pair_plan.vector)}}", version = version, symbol = String(l["symbol"]),
                byref = FG.array_position(String(c_type)) !== :value, container = pair_plan.node)
    end
    is("copy") || return no("its elements ($shown) are built in place by C++ from each initializer, and cannot be copied; a " *
                            "wrapper can only copy")
    if is("text") || !is("plain")
        # The element's own entry, by the compiler's name for it, else by the
        # name in the list's own.
        found = nothing
        skipped = nothing
        for described in (own_types, own_elements), name in (etype, FG.list_element(key)),
            cand in (name isa AbstractString ? FG._scope_suffixes(String(name)) : String[])

            want = _same_type_spelling(cand)
            skipped === nothing && (skipped = get(own_skipped, cand, nothing))
            hits = haskey(described, cand) ? String[cand] :
                   sort!(String[String(k) for k in keys(described) if _same_type_spelling(k) == want])
            for k in hits
                f = described[k]
                (f isa AbstractDict && Int(get(f, "size", 0)) == esize && Int(get(f, "align", 0)) == ealign &&
                 (get(f, "ends", false) == true) == is("ends") && get(f, "copy", false) == true) || continue
                is("text") && !(get(f, "string_symbol", nothing) isa AbstractString) && continue
                found = (k, f)
                break
            end
            found === nothing || break
        end
        found === nothing &&
            return no(is("text") ? "the build compiled no function that builds its elements ($shown) from a Julia string" :
                      (etype isa AbstractString && FG.is_std_pair(etype)) ?
                      "its elements ($shown) are a std::pair or std::tuple the wrapper has no struct for, and it makes none " *
                      "from Julia values" * (pair_plan isa String ? ": " * pair_plan : "") :
                      something(skipped === nothing ? nothing : _unnameable(skipped),
                                "its elements ($shown) are not plain data, and the build has no function that copies one" *
                                (skipped === nothing ? "" : ": $skipped")))
        kind = _kind_from_facts(found[1], found[2])
        kind === nothing && return nothing
    end
    if is("text")
        text_symbol = String(found[2]["string_symbol"])
        (elem, vector, tuple) = ("String", "AbstractVector{<:AbstractString}", "Tuple{Vararg{AbstractString}}")
    elseif kind !== nothing
        # What the wrapper holds one as: this module's plain struct where the
        # type has one, else its bytes (a class only pointed at, a record
        # emitted `mutable`: each is copied from its address).
        elem = "NTuple{$esize, UInt8}"
        forms = String["$(_OWNED){$elem}", "$(_MOVED){$elem}"]
        if haskey(structs, kind.key)
            jn = String(_sanitize_cpp_type_name(kind.key))
            if value_struct(jn) && FG._parse_num(get(structs[kind.key], "byte_size", nothing)) == esize
                elem = jn
                forms = String["$(_OWNED){$elem}", "$(_MOVED){$elem}", elem]
            end
            append!(forms, owners(jn))
        end
        held = "Union{$(join(unique(forms), ", "))}"
        (vector, tuple) = ("AbstractVector{<:$held}", "Tuple{Vararg{$held}}")
    else
        number = _complex_julia_type(etype, esize)
        if number !== nothing
            elem = number
        elseif ekind == 12
            leaf = _array_leaf_struct(etype, esize, structs, value_struct)
            leaf isa Tuple || _views_of(e) === nothing || (leaf = ("NTuple{$esize, UInt8}",))
            leaf isa Tuple || return no(leaf)
            elem = leaf[1]
        elseif ekind == 5
            esize == sizeof(Ptr{Cvoid}) || return nothing
            elem = "Ptr{Cvoid}"
        else
            elem = CxxFunctions._scalar(ekind, esize)
            elem === nothing &&
                return no("its elements ($shown) are $(ekind == 4 ? "a $esize-byte floating-point value" :
                                                       ekind in (2, 3, 8, 9) ? "a $esize-byte integer" :
                                                                               "of a kind no Julia vector holds"), " *
                          "which a Julia vector has no element type for")
        end
        (vector, tuple) = ("AbstractVector{$elem}", "Tuple{Vararg{$elem}}")
    end
    return (key = String(key), id = parse(Int, m.captures[1]), size = size, elem = String(elem), elem_size = esize,
            kind = kind, inner = nothing, views = _views_of(e), text_symbol = text_symbol, vector = vector, tuple = tuple, version = version,
            symbol = String(l["symbol"]), byref = FG.array_position(String(c_type)) !== :value)
end

# Why no unit can name a type, where the compiler said the name is not public
# (`why`, the reason a row was skipped); `nothing` for any other reason.
_unnameable(why) = occursin(r"is a (?:private|protected) member of", String(why)) ?
    "its element type is a private or protected member of a class, which no code outside the class can name" : nothing

"""
    _list_param_spelling(spelled, plan, how) -> String

The Julia type a parameter that is a list of initial values (`_list_plan`)
takes: what it took (`spelled`), a vector, or a tuple. `how.vector` and
`how.tuple` say how each is spelled there (`_list_overload_positions`): `:any`,
any vector or tuple, whose elements are converted; `:exact`, one of exactly the
elements' type (`plan.vector`, `plan.tuple`; a view of `std::complex` takes a
vector of Julia's numbers there too, `plan.numbers`, unless it is `:alone`);
`:none`, not at all. `Any` stays
`Any`. The function loop and the overload prediction both spell it through
this.
"""
function _list_param_spelling(spelled::AbstractString, plan, how)
    spelled == "Any" && return "Any"
    parts = String[]
    how.vector === :none || push!(parts, how.vector in (:exact, :alone) ? plan.vector : "AbstractVector")
    how.vector === :exact && hasproperty(plan, :numbers) && plan.numbers !== nothing && push!(parts, plan.numbers)
    how.tuple === :none || push!(parts, how.tuple === :exact ? plan.tuple : "Tuple")
    return isempty(parts) ? String(spelled) : "Union{$(join(parts, ", ")), $(spelled)}"
end

const _LIST_TAKES_ALL = (vector = :any, tuple = :any)
const _LIST_TAKES_NONE = (vector = :none, tuple = :none)
const _NO_HOW = Dict{Int,Symbol}()     # a function none of whose positions another one's name decides

"""
    _list_overload_positions(functions, struct_types, list_at, vector_at, tuple_at)
        -> Dict{String,Dict{Int,NamedTuple}}

For each mangled symbol, how a position of `func["parameters"]` that is a list
of initial values (`list_at(c_type)`, a `_list_plan`) takes a Julia vector and a
tuple (`_list_param_spelling`'s `how`), where another C++ function of the same
Julia name and as many arguments (a receiver counted) decides it. A position
with no entry takes any (`_LIST_TAKES_ALL`).

No call that reached a function before may be taken from it, and none may have
two methods to choose from. So, by what the other function takes at the
position:

  * any Julia vector (`vector_at` answers `:any`: a `std::vector`, whose
    elements are converted; a `void*`; a pointer to pointers): the list takes
    no vector, and a tuple is its way in;
  * vectors of some element types only (their Julia names: a `const int*`
    takes a `Vector{Cint}`, a `const char*` bytes): the list takes no vector
    when its own elements are of such a type, and otherwise only a vector of
    exactly its own;
  * a tuple (`tuple_at`: a `std::array`): the list takes no tuple;
  * another list: each takes a vector and a tuple of exactly its own elements,
    which tells the two apart; where they are the same to Julia (`int` and an
    enum of `int`, two kinds of `std::shared_ptr`) neither takes any.

A view whose elements also take Julia's complex numbers (`plan.numbers`) takes none
of those where the other function does (`:alone`: a `double _Complex*`).

The same list type in both is no difference: the position tells the two apart no
more than it did.
"""
function _list_overload_positions(functions, struct_types, list_at, vector_at, tuple_at)
    groups = Dict{Tuple{String,Int},Vector{Tuple{String,Int,Vector{Any}}}}()
    for func in functions
        get(func, "is_vararg", false) == true && continue
        (jname, _, injected) = _overload_receiver(func, struct_types)
        ps = Any[p for p in get(func, "parameters", Any[])]
        if injected
            ip = _injected_receiver(func, struct_types)
            pushfirst!(ps, ip === nothing ? Dict{String,Any}() : ip)
        end
        push!(get!(() -> Tuple{String,Int,Vector{Any}}[], groups, (jname, length(ps))),
              (String(get(func, "mangled", get(func, "name", ""))), injected ? 1 : 0, ps))
    end
    out = Dict{String,Dict{Int,typeof(_LIST_TAKES_ALL)}}()
    for gkey in sort!(collect(keys(groups)))
        members = groups[gkey]
        length(unique(first.(members))) >= 2 || continue
        for j in 1:gkey[2]
            lists = Any[list_at(m[3][j]) for m in members]
            all(isnothing, lists) && continue
            for (a, (mangled, skip, _)) in enumerate(members)
                plan = lists[a]
                plan === nothing && continue
                mine = _concrete_sig_type(plan.elem)
                (vector, tuple) = (:any, :any)
                narrow(old, new) = (old === :none || new === :none) ? :none : (old === :alone || new === :alone) ? :alone : :exact
                numbers(p) = hasproperty(p, :numbers) && p.numbers !== nothing ? _concrete_sig_type(p.numbers) : ""
                also = numbers(plan)
                for (b, (other, _, ps)) in enumerate(members)
                    other == mangled && continue
                    if lists[b] !== nothing
                        lists[b].key == plan.key && continue
                        same = _concrete_sig_type(lists[b].vector) == _concrete_sig_type(plan.vector)
                        vector = narrow(vector, same ? :none : !isempty(also) &&
                                        also in (_concrete_sig_type(lists[b].vector), numbers(lists[b])) ? :alone : :exact)
                        tuple = narrow(tuple, same ? :none : :exact)
                        continue
                    end
                    v = vector_at(ps[j])
                    v === nothing ||
                        (vector = narrow(vector, v === :any || mine in v ? :none :
                                         any(t -> also == "AbstractVector{$t}", v) ? :alone : :exact))
                    tuple_at(ps[j]) && (tuple = :none)
                end
                (vector, tuple) == (:any, :any) ||
                    (get!(() -> Dict{Int,typeof(_LIST_TAKES_ALL)}(), out, mangled)[j - skip] = (vector = vector, tuple = tuple))
            end
        end
    end
    return out
end

"The wrapper's constant for a list of initial values (`_list_chunk` defines the ones its text names)."
_list_const(plan) = "_RB_LIST_$(plan.id)"

"""
    _list_chunk(text, plans) -> String

One `const _RB_LIST_<id> = RepliBuild.CxxArrays.List(…)` per type of a list of
initial values the FINAL text names, in id order: derived from the text, like
the ownership kinds some name (`_ownership_kind_chunk`, which must see this
chunk). None names a type of the module, so they sit ahead of its structs.
"""
function _list_chunk(text::AbstractString, plans::AbstractDict)
    ids = sort!(unique(Int[parse(Int, m.captures[1]) for m in eachmatch(r"\b_RB_LIST_(\d+)\b", text)]))
    isempty(ids) && return ""
    io = IOBuffer()
    println(io, "# What the build's compiler said about each C++ list of initial values this wrapper makes from a")
    println(io, "# Julia vector or tuple: its size, its element's, how an element is built and ended, and the")
    println(io, "# function the build compiled to make one (found in the library at first use).")
    done = Set{Int}()
    # A list of lists names the inner one's constant, so that comes first.
    function write_one(p)
        p.inner === nothing || write_one(p.inner)
        p.id in done && return
        push!(done, p.id)
        println(io, "const _RB_LIST_$(p.id) = RepliBuild.CxxArrays.List($(repr(p.key)), $(p.version), $(p.size), $(p.elem_size), ",
                hasproperty(p, :container) ? _container_const(p.kind) :
                p.inner !== nothing ? _list_const(p.inner) : p.kind === nothing ? "nothing" : _ownership_const(p.kind),
                ", $(repr(p.text_symbol)), $(repr(p.symbol)), LIBRARY_PATH)")
    end
    for id in ids
        haskey(plans, id) || Base.error("internal error: the wrapper names _RB_LIST_$id and no list was recorded for it")
        write_one(plans[id])
    end
    println(io)
    return String(take!(io))
end

"""
    _report_lists(plans, refusals, not_lists, text)

The wrap's lines for lists of initial values: how many types a Julia vector or
tuple is taken for (the ones the final `text` names), each type the wrapper
does not carry, with why, and the types the build asked about that its compiler
said are no such list. Silent for a library with none of these.
"""
function _report_lists(plans::AbstractDict, refusals::AbstractDict, not_lists, text::AbstractString)
    used = sort!(String[plans[id].key for id in keys(plans) if occursin(Regex("\\b_RB_LIST_$(id)\\b"), text)])
    isempty(used) ||
        println("  wrap: $(length(used)) C++ list type(s) of initial values (std::initializer_list) take a Julia vector or ",
                "tuple: ", join(first(used, 6), "; "), length(used) > 6 ? "; …" : "")
    for key in sort!(collect(keys(refusals)))
        println("  wrap: ", refusals[key])
    end
    names = sort!(unique(String[String(get(n, "key", "")) for n in not_lists if n isa AbstractDict]))
    isempty(names) ||
        println("  wrap: $(length(names)) type(s) named like a std::initializer_list take no Julia vector or tuple (the ",
                "build's compiler says each is no list of initial values): ", join(first(names, 6), "; "),
                length(names) > 6 ? "; …" : "")
    return
end

# The types named like a `std::array` that `functions` take or return and the build has
# no answer for, each with the build's reason (`skipped`: its row did not compile, no
# header declares it), less the ones its compiler said are none (`named`).
function _unanswered_fixed(functions, own_fixed, skipped, named)
    out = Dict{String,String}()
    for func in functions, x in Any[get(func, "return_type", nothing); get(func, "parameters", Any[])]
        x isa AbstractDict || continue
        key = JLCSIRGenerator.FunctionGen.fixed_array_key(String(something(get(x, "c_type", ""), "")))
        (key === nothing || haskey(own_fixed, key) || key in named || !haskey(skipped, key)) && continue
        out[key] = String(skipped[key])
    end
    return sort!(collect(out))
end

"What the wrapper does with each fixed array the build described: the tuple types taken, and the refusals, printed once."
function _report_fixed(plans::AbstractDict, refusals::AbstractDict, not_fixed, unanswered = ())
    used = sort!(unique(String[p.jtype for p in values(plans) if p isa NamedTuple]))
    isempty(used) ||
        println("  wrap: $(length(used)) C++ fixed array type(s) (std::array) also take a Julia tuple or a Ref of one, as: ",
                join(first(used, 8), ", "), length(used) > 8 ? ", …" : "")
    for key in sort!(collect(keys(refusals)))
        println("  wrap: ", refusals[key])
    end
    names = sort!(unique(String[String(get(n, "key", "")) for n in not_fixed if n isa AbstractDict]))
    isempty(names) ||
        println("  wrap: $(length(names)) type(s) named like a std::array take no Julia tuple (the build's compiler says ",
                "each is no fixed array): ", join(first(names, 6), "; "), length(names) > 6 ? "; …" : "")
    for (k, why) in unanswered
        println("  wrap: C++ `", replace(k, r"[\r\n`]" => " "), "` takes no Julia tuple: ",
                "the build could not ask its compiler what it is (", replace(why, r"[\r\n]+" => " "), ")")
    end
    return
end

"""
The Julia type a position takes once it also takes a Julia vector for an array
(`_array_plan`), where no overload set disagrees on it: what it took, or a
vector. `Any` stays `Any`. The function loop and the overload prediction both
spell it through this.
"""
_array_param_spelling(spelled::AbstractString) =
    spelled == "Any" ? "Any" : "Union{AbstractVector, $(spelled)}"

"""
    _array_strict(plan, pointer_type) -> String

The Julia type an array parameter takes at a position an overload set
disagrees on: a Julia vector of exactly the element type (`plan.vector`, so
`f(std::vector<int>)` and `f(std::vector<double>)` are told apart by what the
vector holds; a `CppVector` of that element type is one too), a pointer to the
type (`pointer_type`, the wrapper's typed pointer where the type has a
placeholder struct), and the forms the wrapper holds one as, by its bytes'
size. An array of an enum also takes a vector of its integers (`plan.integers`),
and one of `std::complex` a vector of Julia's numbers (`plan.numbers`), unless
`integers` is false: another overload takes those. Anywhere else the
position is what it was (`_array_param_spelling`), and any vector passes and is
converted.
"""
function _array_strict(plan, pointer_type::AbstractString; integers::Bool = true)
    bytes = "NTuple{$(plan.kind.size), UInt8}"
    second = something(plan.integers, plan.numbers, Some(nothing))
    also = integers && second !== nothing ? ", $second" : ""
    return "Union{$(plan.vector)$(also), $(pointer_type), $(bytes), Base.RefValue{$(bytes)}, $(_OWNED){$(bytes)}, " *
           "$(_MOVED){$(bytes)}, Base.RefValue{$(_OWNED){$(bytes)}}}"
end

"""
What an array's position takes where the Julia vector goes to another overload (a pointer
to the same elements) and a container beside it takes values of its own: `_array_strict`
without the vector, so its own objects reach it and nothing else does.
"""
function _array_objects(plan, pointer_type::AbstractString)
    s = _array_strict(plan, pointer_type; integers = false)
    return replace(s, "Union{$(plan.vector), " => "Union{"; count = 1)
end

"""
    _array_overload_positions(functions, ccall_param_type, vector_at) -> Dict{String,Set{Int}}

For each mangled symbol, the positions in `func["parameters"]` where another
C++ function of the same Julia name and as many parameters ALSO takes a Julia
vector of the same element type, as something else: `vector_at(c_type, ccall
type)` answers `nothing`, or what a position takes a Julia vector as at a
strict position and what takes it (`(vector type, what)`: an array's own key,
or `"pointer"` for a pointer to those elements, which a strict position takes
as an `AbstractVector{T}` too). A receiver the metadata lists is not counted.

An array takes no Julia vector at such a position (`_array_plan` is not acted
on there): the two methods would be spelled differently there and both take a
`Vector{T}`, which is an ambiguity. So the vector goes where it went before
there were arrays, to the pointer, and never to both. The rule
`_text_overload_positions` is for text.

Two overloads that take the SAME array type at a position are not this case:
they are spelled alike there, so the position tells them apart no more and no
less than it did before (`Clipper64::Execute(ClipType, FillRule, PolyTree64&,
Paths64&)` beside `Execute(ClipType, FillRule, Paths64&, Paths64&)`: the last
position is the same vector in both, and both take a Julia vector there).
"""
function _array_overload_positions(functions, ccall_param_type, vector_at)
    Taken = Union{Nothing,Tuple{String,String}}
    groups = Dict{Tuple{String,Int},Vector{Tuple{String,Int,Vector{Taken}}}}()
    for func in functions
        get(func, "is_vararg", false) == true && continue
        raw = get(func, "parameters", Any[])
        func_name = String(get(func, "name", ""))
        mangled = String(get(func, "mangled", func_name))
        class_name = String(get(func, "class", ""))
        jname = get(func, "is_method", false) == true && !isempty(class_name) ? "$(class_name)_$(func_name)" : func_name
        jname = _julia_function_name(jname, mangled)
        skip = (!isempty(raw) && get(raw[1], "name", "") == "this") ? 1 : 0
        taken = Taken[vector_at(String(get(p, "c_type", "")),
                                ccall_param_type(String(get(p, "julia_type", "Any")), String(get(p, "c_type", ""))))
                      for p in raw[skip+1:end]]
        push!(get!(() -> Tuple{String,Int,Vector{Taken}}[], groups, (jname, length(taken))), (mangled, skip, taken))
    end
    out = Dict{String,Set{Int}}()
    for key in sort!(collect(keys(groups)))
        members = groups[key]
        length(unique(first.(members))) >= 2 || continue
        for j in 1:key[2]
            for (mangled, skip, taken) in members
                t = taken[j]
                (t === nothing || t[2] == "pointer") && continue
                # ...counted by symbol: one function listed twice is one.
                any(m -> m[1] != mangled && m[3][j] !== nothing && m[3][j][1] == t[1] && m[3][j][2] != t[2], members) &&
                    push!(get!(() -> Set{Int}(), out, mangled), j + skip)
            end
        end
    end
    return out
end

"""
    _array_const_shadowed(functions, writes, reads) -> Set{String}

The mangled symbols of overloads that take an array by `const&` (or by value,
or by `&&`) where another overload of the same name takes the same parameters
with that array by a reference that is not `const`, and a Julia vector goes to
both (`reads(c_type)` and `writes(c_type)` answer for a parameter's C type).
Both are one Julia signature. C++ gives a vector that is not `const` to the
overload that may write it, and a Julia `Vector` is such a vector: that one is
wrapped, with its result written back, and the read-only twin is not emitted,
where the dedup would have kept whichever came last. The rule
`_rvalue_shadowed` is for `T&&` beside `const T&`.
"""
function _array_const_shadowed(functions, writes, reads)::Set{String}
    # A parameter list with every reference and qualifier cut: twins are equal in it.
    bare(c) = replace(replace(replace(String(c), r"\b(const|volatile)\b\s*" => ""), r"\s+" => ""), r"&+$" => "")
    key(f) = (String(get(f, "name", "")), String(get(f, "class", "")),
              String[bare(get(p, "c_type", "")) for p in get(f, "parameters", Any[])])
    by_key = Dict{Any,Vector{Any}}()
    for f in functions
        push!(get!(() -> Any[], by_key, key(f)), f)
    end
    out = Set{String}()
    for k in keys(by_key)
        fs = by_key[k]
        length(fs) >= 2 || continue
        for f in fs, g in fs
            f === g && continue
            pf = get(f, "parameters", Any[])
            pg = get(g, "parameters", Any[])
            # `g` writes an array at a position where `f` reads it, and
            # everywhere else the two are spelled the same.
            differs = false
            same = true
            for (a, b) in zip(pf, pg)
                (ca, cb) = (String(get(a, "c_type", "")), String(get(b, "c_type", "")))
                if reads(ca) && writes(cb)
                    differs = true
                elseif replace(ca, r"\s+" => "") != replace(cb, r"\s+" => "")
                    same = false
                end
            end
            (differs && same) && push!(out, String(get(f, "mangled", "")))
        end
    end
    return out
end

"""
    _array_return_doc(doc, jtype) -> String

`doc`, a function's docstring, saying that it returns `jtype`, a Julia vector
copied from the C++ array, in the signature line and under `# Returns`.
"""
function _array_return_doc(doc::AbstractString, jtype::AbstractString)
    isempty(doc) && return String(doc)
    out = replace(String(doc), r"(\) -> )[^\n]*" => SubstitutionString("\\1" * escape_string(jtype)); count = 1)
    return replace(out, r"(# Returns\n\s*- )`[^\n]*" =>
        SubstitutionString("\\1`" * escape_string(jtype) * "`: a copy of the C++ array's elements."); count = 1)
end

"""
    _array_value_wrapper_pair(julia_name, param_sig, comment, read_body, held_body, plan; doc_comment) -> String

The functions for an array returned by value (`_array_plan`): `<name>`, whose
body (`read_body`) has C++ build the array in storage of the wrapper's, copies
its elements into a Julia vector and ends it; and `<name>_held`, whose body
(`held_body`) is what `<name>` was before a wrapper read arrays: the C++
object itself, held where C++ built it, for a function that takes one by
reference and changes it. With `held_body === nothing` only `<name>` is
written (the library has a function whose wrapper is named `<name>_held`, or
the wrapper cannot hold the object).
"""
function _array_value_wrapper_pair(julia_name::AbstractString, param_sig::AbstractString, comment::AbstractString,
                                   read_body::AbstractString, held_body, plan; doc_comment::AbstractString = "")::String
    shown = replace(plan.key, r"[\r\n`]" => " ")
    read = """
    $doc_comment
    function $julia_name($param_sig)::$(_strings_type(plan))
        $comment
    $read_body
    end

    """
    held_body === nothing && return read
    return read * """
    \"\"\"
        $(julia_name)_held($param_sig) -> $(_OWNED){NTuple{$(plan.kind.size), UInt8}}

    `$julia_name`, with what it returns left as the C++ `$shown` it is: the object,
    held where C++ built it, for a function that takes one by reference and
    changes it. Its destructor runs when Julia collects it, or at
    `RepliBuild.release!(x)`. `$julia_name` copies its elements into a Julia vector.
    \"\"\"
    function $(julia_name)_held($param_sig)
        $comment
    $held_body
    end

    """
end

"The wrapper's constant for an array type (`_array_shape_chunk` defines the ones its text names)."
_array_const(kind) = "_RB_ARR_$(kind.id)"

"""
    _array_shape_chunk(text, plans) -> String

One `const _RB_ARR_<id> = RepliBuild.CxxArrays.Shape(…)` per array type the
FINAL text names, in id order: derived from the text, like the ownership
kinds it names (`_ownership_kind_chunk`, which must see this chunk), so a
chunk the dedup dropped leaves no constant.
"""
function _array_shape_chunk(text::AbstractString, plans::AbstractDict)
    ids = sort!(unique(Int[parse(Int, m.captures[1]) for m in eachmatch(r"\b_RB_ARR_(\d+)\b", text)]))
    isempty(ids) && return ""
    io = IOBuffer()
    println(io, "# What the build's compiler said about each C++ array type this wrapper takes a Julia vector")
    println(io, "# for, or reads into one: how many levels of arrays it is, the size of what it holds, and the")
    println(io, "# two functions the build compiled for it (found in the library at first use).")
    for id in ids
        haskey(plans, id) || Base.error("internal error: the wrapper names _RB_ARR_$id and no array was recorded for it")
        p = plans[id]
        println(io, "const _RB_ARR_$id = RepliBuild.CxxArrays.Shape($(_ownership_const(p.kind)), $(p.version), $(p.depth), ",
                "Int[$(join(p.strides, ", "))], $(p.text), $(p.leaf_size), $(repr(p.make_symbol)), ",
                "$(repr(p.data_symbol)), LIBRARY_PATH)")
    end
    println(io)
    return String(take!(io))
end

"""
    _array_ref_wrapper_pair(julia_name, param_sig, head, call, plan; doc_comment, with_ptr) -> String

The two functions for an array returned by `const&` (`_array_plan`): `<name>`,
which copies the elements of the array the reference names into a Julia
vector, and `<name>_ptr`, which returns the address as the function always
did. `within` is where the elements are copied when the call builds its
arguments (`_within_call`). `head` is what a body opens with and `call` the expression that makes the
call and gives the address, as for a `const std::string&`
(`_string_ref_wrapper_pair`). With `with_ptr = false` only `<name>` is
written: the library has a function whose wrapper is named `<name>_ptr`.
"""
function _array_ref_wrapper_pair(julia_name::AbstractString, param_sig::AbstractString, head::AbstractString,
                                 call::AbstractString, plan; doc_comment::AbstractString = "",
                                 with_ptr::Bool = true, within::Union{Nothing,Function} = nothing)::String
    shown = replace(plan.key, r"[\r\n`]" => " ")
    body = _reference_body(head, call, "$julia_name: the library returned a null reference where a C++ array was expected.",
                           _strings_of(plan, "RepliBuild.CxxArrays.read($(plan.jtype), $(_array_const(plan.kind)), ptr)"), within)
    read = """
    $doc_comment
    function $julia_name($param_sig)::$(_strings_type(plan))
    $(with_ptr ? "" : "    # The address of this array is not offered as `$(julia_name)_ptr`: the library has a function of that name.\n")$body
    end

    """
    with_ptr || return read
    return read * """
    \"\"\"
        $(julia_name)_ptr($param_sig) -> Ptr

    The address of the C++ `$shown` `$julia_name` reads: the library's own
    object, not a copy. It is good for as long as the library keeps the object.
    `RepliBuild.elements(p)` reads its elements where they are.$(_temporary_address_doc(within))
    \"\"\"
    function $(julia_name)_ptr($param_sig)
    $(head)return $call
    end

    """
end

"""
    _fixed_return_wrapper_pair(julia_name, param_sig, head, call, plan, by_ref, was; doc_comment, with_sibling) -> String

The functions for a fixed array (`std::array<T, N>`, `_fixed_type_plan`)
returned by value or by `const&`: `<name>`, which returns the tuple
(`plan.jtype`); and the form `<name>` returned before, as a sibling. By value
the tuple is the bytes of the wrapper's struct of the array (`was`), which
the call returns and `Base.reinterpret` reads as the tuple: the build's
compiler said the array is its elements and nothing else, and the struct is
the C layout. The sibling `<name>_struct` returns that struct. By `const&` the
tuple is read from the address the call returns, a copy of what the library
keeps, made inside the call when it builds its arguments (`within`,
`_within_call`); the sibling `<name>_ptr` returns the address. `head` is what a body
opens with and `call` the expression that makes the call. With
`with_sibling = false` only `<name>` is written: the library has a function
whose wrapper has the sibling's name.
"""
function _fixed_return_wrapper_pair(julia_name::AbstractString, param_sig::AbstractString, head::AbstractString,
                                    call::AbstractString, plan, by_ref::Bool, was::AbstractString;
                                    doc_comment::AbstractString = "", with_sibling::Bool = true,
                                    within::Union{Nothing,Function} = nothing)::String
    shown = replace(plan.key, r"[\r\n`]" => " ")
    sib = by_ref ? "$(julia_name)_ptr" : "$(julia_name)_struct"
    note = with_sibling ? "" :
        "    # What this function returned before is not offered as `$sib`: the library has a function of that name.\n"
    body = by_ref ?
        note * _reference_body(head, call, "$julia_name: the library returned a null reference where a C++ array was expected.",
                               "Base.unsafe_load(Ptr{$(plan.jtype)}(ptr))", within) :
        "$(note)$(head)return Base.reinterpret($(plan.jtype), $call)"
    read = """
    $doc_comment
    function $julia_name($param_sig)::$(plan.jtype)
    $body
    end

    """
    with_sibling || return read
    # The sibling's body is what `<name>`'s was: its comment says so.
    head = replace(head, "; the std::array comes back as its tuple" => "; the std::array as it came before it was a tuple")
    return read * (by_ref ? """
    \"\"\"
        $(sib)($param_sig) -> $was

    The address of the C++ `$shown` `$julia_name` reads: the library's own
    array, not a copy, good for as long as the library keeps it.$(_temporary_address_doc(within))
    `$julia_name` returns a copy of its elements as a tuple.
    \"\"\"
    function $(sib)($param_sig)
    $(head)return $call
    end

    """ : """
    \"\"\"
        $(sib)($param_sig) -> $was

    `$julia_name`, with what it returns left as the wrapper's struct of the C++
    `$shown`, which `$julia_name` returned before it returned the tuple.
    `convert($(plan.jtype), x)` gives the tuple.
    \"\"\"
    function $(sib)($param_sig)
    $(head)return $call
    end

    """)
end

"""
    _report_arrays(plans, refusals, not_arrays, text)

The wrap's lines for arrays: how many C++ array types a Julia vector is taken
for and read into (the ones the final `text` names), each type the build
described that the wrapper does not carry, with why, and the types the build
asked about that its compiler said are no array. Silent for a library with
none of these.
"""
function _report_arrays(plans::AbstractDict, refusals::AbstractDict, not_arrays, text::AbstractString)
    used = String[plans[id].jtype for id in keys(plans) if occursin(Regex("\\b_RB_ARR_$(id)\\b"), text)]
    shown = sort!(unique(used))
    isempty(used) ||
        println("  wrap: $(length(used)) C++ array type(s) take a Julia vector or come back as one, their elements copied ",
                "by the functions the build compiled, as: ", join(first(shown, 8), ", "), length(shown) > 8 ? ", …" : "")
    for key in sort!(collect(keys(refusals)))
        println("  wrap: ", refusals[key])
    end
    names = sort!(unique(String[String(get(n, "key", "")) for n in not_arrays if n isa AbstractDict]))
    isempty(names) ||
        println("  wrap: $(length(names)) type(s) named like an array take no Julia vector (the build's compiler says ",
                "each is no contiguous array): ", join(first(names, 6), "; "), length(names) > 6 ? "; …" : "")
    return
end

"""
    _reference_body(head, call, null_error, value, within) -> String

The body of a function that reads what the reference it is given names: the
address in `ptr`, an error for a null one, then `value`, an expression over
`ptr`. With `within` (`_within_call`) all three are inside the call.
"""
function _reference_body(head::AbstractString, call::AbstractString, null_error::AbstractString,
                         value::AbstractString, within::Union{Nothing,Function})::String
    within === nothing && return """
    $(head)ptr = Base.convert(Ptr{Cvoid}, $call)
        ptr == C_NULL && Base.error($(repr(null_error)))
        return $value"""
    return "$(head)return " * within(c -> """
    begin
            ptr = Base.convert(Ptr{Cvoid}, $c)
            ptr == C_NULL && Base.error($(repr(null_error)))
            $value
        end""")
end

"""
    _value_return(call, read, within) -> String

The `return` of a body that reads what the call returned by its bytes, a view or a
container of plain data: `read` writes the expression around the call's text. The bytes
may point into an argument, so with `within` (`_within_call`) the read is inside the call.
"""
_value_return(call::AbstractString, read, within::Union{Nothing,Function})::String =
    "return " * (within === nothing ? read(call) : within(read))

"""
    _string_ref_return_plan(c_ret, record_abi) -> nothing | StdStrings.Reader

How a `const std::basic_string<char, …>&` a function returns is read into a
`String`: the reader for the layout the build recorded (`record_abi`'s
`string_layout`), any allocator, since only the characters and their count
are read and nothing is built or ended. `nothing` for anything else, which
keeps the address: a reference that is not `const` (the caller may mean to
write through it), a pointer (it may be null, and may be an array), a wide
string, a layout `StdStrings` does not decode, metadata from before the
layout was recorded.

The string is read where it is, while the call's result is still good: a
reference to a member or a static outlives the call, and the `String` is a
copy that no later change reaches. The address stays available under
`<name>_ptr`, as for a `char*` return.
"""
function _string_ref_return_plan(c_ret::AbstractString, record_abi)
    FG = JLCSIRGenerator.FunctionGen
    t = strip(String(c_ret))
    (endswith(t, "&") && !endswith(t, "&&")) || return nothing
    core = strip(t[1:prevind(t, end)])
    (occursin(r"^const\s", core) || occursin(r"\sconst$", core)) || return nothing
    core = FG._strip_top_cv(core)
    occursin(r"[*&(\[]", FG._outside_template_args(core)) && return nothing
    for cand in FG._scope_suffixes(core)
        (startswith(cand, "basic_string<") && haskey(record_abi, cand)) || continue
        entry = record_abi[cand]
        entry isa AbstractDict || return nothing
        layout = get(entry, "string_layout", nothing)
        layout isa AbstractDict || return nothing
        r = StdStrings.string_reader(layout)
        return r isa StdStrings.Reader ? r : nothing
    end
    return nothing
end

"""
    _string_ref_wrapper_pair(julia_name, param_sig, head, call, reader; doc_comment) -> String

The two functions for a `const std::string&` return (`_string_ref_return_plan`):
`<name>`, which reads the string the reference names into a `String`, and
`<name>_ptr`, which returns the address as the function always did. `head` is
what a body opens with (the tier's comment, the argument setup) and `call` the
expression that makes the call and gives the address. Where the call builds its
arguments, `within` (`_within_call`) is where the string is read.

With `with_ptr = false` only `<name>` is written, and a comment says why: the
library has a function whose wrapper is named `<name>_ptr` already, and two
definitions of one method are a wrapper that does not load.
"""
function _string_ref_wrapper_pair(julia_name::AbstractString, param_sig::AbstractString, head::AbstractString,
                                  call::AbstractString, reader; doc_comment::AbstractString = "",
                                  with_ptr::Bool = true, within::Union{Nothing,Function} = nothing)::String
    body = _reference_body(head, call, "$julia_name: the library returned a null reference where a std::string was expected.",
                           "RepliBuild.StdStrings.read_string(ptr, $(_reader_literal(reader)))", within)
    with_ptr || return """
    $doc_comment
    function $julia_name($param_sig)::String
        # The address of this std::string is not offered as `$(julia_name)_ptr`: the library has a function of that name.
    $body
    end

    """
    return """
    $doc_comment
    function $julia_name($param_sig)::String
    $body
    end

    \"\"\"
        $(julia_name)_ptr($param_sig) -> Ptr{Cvoid}

    The address of the `std::string` `$julia_name` reads: the library's own
    object, not a copy. It is good for as long as the library keeps the object.$(_temporary_address_doc(within))
    \"\"\"
    function $(julia_name)_ptr($param_sig)
    $(head)return $call
    end

    """
end

# The complete-object constructor (`C1`) for a constructor the DWARF spelled
# unified (`C4`) or as the base-object variant (`C2`), ABI tags kept: the
# build's derivation (`Compiler._complete_object_constructor`), which asks
# whether the wrapper can find it.
_complete_object_ctor(sym::AbstractString) = _complete_object_constructor(sym)

_reader_literal(r) = "RepliBuild.StdStrings.Reader($(repr(r.kind)), $(r.ptr), $(r.len), $(r.flag_bit), " *
                     "$(r.short_data), $(r.short_len_bit), $(r.short_len_bits))"

"""
    _thunks_named_in_text(text, taken) -> Set{String}

The mangled symbols whose thunk the emitted `text` calls, in every spelling a
call site has: `"_mlir_ciface_<m>_thunk"` (JIT), an AOT slot `_FPTR_x[]`
resolved through `taken` (`_aot_fptr_const_name!`), and an AOT virtual
`ccall((:thunk_<m>, THUNKS_LIBRARY_PATH), …)`. The thunk manifest is the set
wrap derived intersected with this: a chunk `_dedup_method_chunks` dropped
must not leave a thunk the JIT compiles for no call site (87 across the Hub,
2026-11-13).
"""
function _thunks_named_in_text(text::AbstractString, taken::Dict{String,String})::Set{String}
    # `_thunk_inplace` too: a return built in the caller's buffer
    # (`FunctionGen.thunk_symbol`); `\b` alone stops at neither.
    out = Set{String}(String(m.captures[1])
                      for m in eachmatch(r"_mlir_ciface_(\S+?)_thunk(?:_inplace)?\b", text))
    for m in eachmatch(r"\b(_FPTR_\w+)\b", text)
        haskey(taken, m.captures[1]) &&
            push!(out, replace(taken[m.captures[1]], r"_thunk(?:_inplace)?$" => ""))
    end
    for m in eachmatch(r"ccall\(\(:thunk_(\S+?),\s*THUNKS_LIBRARY_PATH\)", text)
        push!(out, String(m.captures[1]))
    end
    return out
end

function _cpp_this_param(class_name::AbstractString, func_name::AbstractString,
                         struct_types)
    isempty(class_name) && return nothing

    bare_class = _cpp_innermost_scope(class_name)
    safe_class = _sanitize_cpp_type_name(bare_class)
    safe_class = replace(safe_class, r"[^A-Za-z0-9_]" => "")
    # A class that keeps its own underscores (`_type_name_plan`) is spelled so here.
    if safe_class == _curated_cpp_type_name(bare_class)
        safe_class = replace(safe_class, r"_+"        => "_")
        safe_class = String(strip(safe_class, '_'))
    end
    # Garbled (empty, or an operator spelling) — no usable Julia type name.
    if isempty(safe_class) || startswith(safe_class, "operator")
        safe_class = "Cvoid"
    end
    safe_class == "Cvoid" && return nothing

    known_class = bare_class in struct_types || safe_class in struct_types
    (known_class || _is_ctor_or_dtor_cpp(class_name, func_name)) || return nothing

    return Dict{String,Any}(
        "name" => "this",
        "c_type" => String(class_name) * "*",
        "julia_type" => known_class ? "Ptr{" * safe_class * "}" : "Ptr{Cvoid}",
        "position" => 0,
        "is_synthesized" => true
    )
end

"""
    _julia_field_layout(t, jl_layouts, jl_mutable) -> Union{Tuple{Int,Int},Nothing}

`(sizeof, alignment)` Julia gives a struct FIELD of emitted type `t`, or `nothing`
when it is not known here. Primitives come from GeneratorC's table
(`_C_PRIM_FIELD_LAYOUT`, same module), so both generators measure a field the
same way. A `mutable struct` field is a reference: pointer-sized, whatever the
type's own size.
"""
function _julia_field_layout(t::AbstractString, jl_layouts, jl_mutable)
    t = String(strip(t))
    haskey(_C_PRIM_FIELD_LAYOUT, t) && return _C_PRIM_FIELD_LAYOUT[t]
    (startswith(t, "Ptr{") || t == "Cstring") && return (8, 8)
    t in jl_mutable && return (8, 8)
    haskey(jl_layouts, t) && return jl_layouts[t]
    m = match(r"^NTuple\{(\d+),\s*(.+)\}$", t)
    if m !== nothing
        el = _julia_field_layout(String(m.captures[2]), jl_layouts, jl_mutable)
        el === nothing && return nothing
        return (parse(Int, m.captures[1]) * el[1], el[2])
    end
    return nothing
end

"""
    _prove_julia_layout(plan, byte_size, jl_layouts, jl_mutable)
        -> Union{Tuple{Int,Int},Symbol}

`plan` is the field list a struct would be emitted with, in order: `(julia type,
DWARF offset)` for a member, `(julia type, nothing)` for a pad. Returns the
struct's Julia `(sizeof, alignment)` when every member lands on its DWARF offset
and the struct on `byte_size`; `:mismatch` when Julia's layout provably differs;
`:unknown` when some field cannot be measured here, and the caller keeps its
previous behaviour.
"""
function _prove_julia_layout(plan, byte_size::Int, jl_layouts, jl_mutable)
    cur = 0
    maxal = 1
    for (t, off) in plan
        lay = _julia_field_layout(t, jl_layouts, jl_mutable)
        lay === nothing && return :unknown
        (sz, al) = lay
        cur = _align_up(cur, al)
        off !== nothing && cur != off && return :mismatch
        cur += sz
        maxal = max(maxal, al)
    end
    total = _align_up(cur, maxal)
    return total == byte_size ? (total, maxal) : :mismatch
end

const _SSE_JULIA_TYPES = ("Cfloat", "Cdouble", "Float16", "Float32", "Float64", "ComplexF32", "ComplexF64")

"""
    _type_has_sse(julia_type, dwarf_structs, record_key, is_enum; seen) -> Bool

Whether the C type a member's `julia_type` spells may hold a `float` or
`double`, which SysV puts in an SSE eightbyte: a floating scalar, an array of
one, or a record holding one at any depth, bases included. Integers, pointers
and enums do not. `record_key(name)` maps a record name to its `dwarf_structs`
key or `nothing`; a type that is neither resolved nor known counts as holding
one.
"""
function _type_has_sse(jt::AbstractString, dwarf_structs, record_key, is_enum;
                       seen::Set{String} = Set{String}())::Bool
    jt = String(strip(jt))
    jt in _SSE_JULIA_TYPES && return true
    (startswith(jt, "Ptr{") || haskey(_C_PRIM_FIELD_LAYOUT, jt)) && return false
    am = match(r"^NTuple\{\d+,\s*(.+)\}$", jt)
    am !== nothing && return _type_has_sse(am.captures[1], dwarf_structs, record_key, is_enum; seen)
    is_enum(jt) && return false
    key = record_key(jt)
    key === nothing && return true
    key in seen && return false
    push!(seen, key)
    info = dwarf_structs[key]
    for b in get(info, "base_classes", [])
        bt = replace(String(get(b, "type", "")), r"^(class|struct)\s+" => "")
        isempty(bt) && continue
        _type_has_sse(bt, dwarf_structs, record_key, is_enum; seen) && return true
    end
    for m in get(info, "members", [])
        # A static member is not part of the object.
        get(m, "offset", nothing) === nothing && !haskey(m, "bit_size") && continue
        _type_has_sse(String(get(m, "julia_type", "Any")), dwarf_structs, record_key, is_enum; seen) &&
            return true
    end
    return false
end

"""
    _crosses_small_blob(func, dwarf_structs, record_abi, blob_names) -> Bool

Whether `func` passes or returns by value, at 16 bytes or less, a record whose
Julia type puts bytes where C has a `float` or `double` (`blob_names`,
sanitized names): one the struct emitter wrote as a byte blob, or one with a
field it wrote as bytes because the member's type cannot be named there. A
ccall would carry those bytes, and `NTuple{N,UInt8}` claims INTEGER for every
SysV eightbyte where the record may have SSE ones, so such a function goes to
the thunk, which lays the record out from DWARF. Above 16 bytes a record
crosses in memory on both ABIs and the bytes are exact.
"""
function _crosses_small_blob(func, dwarf_structs, record_abi, blob_names)::Bool
    isempty(blob_names) && return false
    ts = Iterators.flatten(((get(func["return_type"], "c_type", ""),),
                            (get(p, "c_type", "") for p in func["parameters"])))
    for t in ts
        kind, key = JLCSIRGenerator.FunctionGen.by_value_crossing(String(t), dwarf_structs, record_abi)
        kind === :layout || continue
        jname = replace(replace(replace(_sanitize_cpp_type_name(key), "*" => "Ptr"), "&" => "Ref"),
                        r"[^a-zA-Z0-9_]" => "_")
        jname in blob_names && 1 <= _parse_dwarf_size(dwarf_structs[key]) <= 16 && return true
    end
    return false
end

"""
    _record_name_as_emitted(julia_type, records) -> String

The name a signature must use for a record or enum the module emits. A C++ type
named after a Base binding (`Pair`, `Vector`, `Type`, `String`, …) is emitted
as `c_<name>` by `_sanitize_cpp_type_name`, but parameter and return types kept
the raw name. `p::Pair` then meant `Base.Pair`: the emitted `c_Pair` could not
dispatch, and a `Base.Pair{Int,Int}` passed instead was marshalled as the
struct's bytes. Only a bare name, or one directly under `Ptr{…}`/`Ref{…}`, that
IS a record or enum in the metadata is rewritten; builtin spellings (`Cint`,
`Any`) never are.
"""
function _record_name_as_emitted(julia_type::AbstractString, records)::String
    m = match(r"^(Ref|Ptr)\{([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)\}$", julia_type)
    if m !== nothing
        inner = String(m.captures[2])
        inner in records || return String(julia_type)
        return "$(m.captures[1]){$(_sanitize_cpp_type_name(inner))}"
    end
    return julia_type in records ? _sanitize_cpp_type_name(String(julia_type)) : String(julia_type)
end

"The type inside every `Ref{…}` and `Ptr{…}` around `julia_type` (`Ref{Ptr{X}}` → `X`)."
function _innermost_pointee(julia_type::AbstractString)::String
    t = String(julia_type)
    while (m = match(r"^(?:Ref|Ptr)\{(.*)\}$", t)) !== nothing
        t = String(m.captures[1])
    end
    return t
end

"""
    _reference_to_pointer_type(julia_type, c_type) -> String

A parameter's Julia type with every pointer level its C spelling puts in front
of a reference: `X*&`, `X* const&` (which DWARF spells `const X*&`) and
`const X* const&` are the address of an `X*`, `Ref{Ptr{X}}`, which a caller
passes as `Ref(p)` for a `p::Ptr{X}`, or as a `Ptr{Ptr{X}}`. A build before
2026-12-12 typed a reference to a pointer to a record `Ref{X}`, one level
short: the position took the object, and C++ read its bytes as a pointer (or
wrote one into them). Anything else is returned as it is.
"""
function _reference_to_pointer_type(julia_type::AbstractString, c_type::AbstractString)::String
    m = match(r"^Ref\{(.+)\}$", String(julia_type))
    m === nothing && return String(julia_type)
    r = match(r"(\*+)\s*(?:const\s*)?&&?$", String(strip(c_type)))
    r === nothing && return String(julia_type)
    want = length(r.captures[1])
    inner = String(m.captures[1])
    have, t = 0, inner
    while (p = match(r"^Ptr\{(.+)\}$", t)) !== nothing
        have += 1
        t = String(p.captures[1])
    end
    have >= want && return String(julia_type)
    for _ in 1:(want - have)
        inner = "Ptr{$inner}"
    end
    return "Ref{$inner}"
end

"Whether a parameter is a reference to a pointer (`X*&`, `X* const&`), by its C spelling."
_is_pointer_reference(c_type::AbstractString) = occursin(r"\*\s*(?:const\s*)?&&?$", String(strip(c_type)))

"""
    _managed_safe_wrapper(julia_name, param_sig, param_names, julia_return_type, deleters, idiomatic_classes)
        -> Union{Nothing,Tuple{String,String}}

The `<f>_safe` wrapper of a function that returns a pointer to a class with a
`Managed<X>` type, as `(chunk, name)`: the same call, its result owned by a
`Managed<X>`. `nothing` when the return is no such pointer, or the class has an
idiomatic wrapper instead. It calls the function's own wrapper, so it is the
same text whichever tier that wrapper dispatches through.
"""
function _managed_safe_wrapper(julia_name::AbstractString, param_sig::AbstractString, param_names,
                               julia_return_type::AbstractString, deleters, idiomatic_classes)
    (startswith(julia_return_type, "Ptr{") && endswith(julia_return_type, "}")) || return nothing
    target_struct = julia_return_type[5:end-1]
    # Sanitize target struct name to match ManagedX keys
    safe_target = _sanitize_cpp_type_name(target_struct)
    ((haskey(deleters, safe_target) || haskey(deleters, target_struct)) &&
     !haskey(idiomatic_classes, safe_target) && !haskey(idiomatic_classes, target_struct)) || return nothing
    # The `delete` the build compiled for a class Julia makes with `new`
    # (step 3 of the deleters, marked "delete") ends what `Managed<X>(args...)`
    # made. It says nothing about a pointer a library function returns: on
    # llama.cpp, `llama_model_get_vocab` hands back the model's own vocabulary,
    # and an owning wrapper of it would delete what the model still uses.
    get(deleters, target_struct, get(deleters, safe_target, "")) == "delete" && return nothing
    managed_name = "Managed$safe_target"
    safe_func_name = "$(julia_name)_safe"
    # Use original param_names (not ccall_args which may have converted names
    # like "a_c" that don't exist in the safe wrapper's scope)
    safe_call_args = join(param_names, ", ")
    return ("""
    \"""
        $safe_func_name($param_sig) -> $managed_name

    Safe wrapper for `$julia_name` that returns a managed object with automatic finalization.
    \"""
    function $safe_func_name($param_sig)::$managed_name
        ptr = $julia_name($safe_call_args)
        return $managed_name(ptr)
    end
    """, safe_func_name)
end

# The argument a factory class's one inner constructor takes before the handle,
# when its type is defined apart from its constructors (`_idiomatic_early_type`).
# `Base.`-qualified: the module's namespace is the library's, and a C++ class
# named `Val` would otherwise be the one called.
const _IDIOMATIC_ADOPT = "Base.Val(:_rb_adopt)"

"""
    _factory_ctor_plan(factories, julia_name; is_enum) -> Vector{NamedTuple}

The constructors a factory class (the idiomatic wrapper) gets, one per
factory function, in the factories' order: `factory` (the function's Julia
name, `julia_name(name, mangled)`, the main loop's derivation), `sig_parts`
(`name::Type` per parameter), `call_args`, and `tagged`.

A constructor takes the factory's parameters, so two factories whose
parameters have one Julia dispatch signature gave the class one method
twice: `make_animal(int legs)` and `make_animal_doubled(int half)` both made
`Animal(::Cint)`. Included as a file the later definition replaced the
earlier with no message (`Animal(Cint(4))` made 8 legs), and in a
precompiled package Julia refused the overwrite, so the package did not load
(2026-11-18). The dedup keyed on the parameter TEXT, names included.

Signatures are compared as `_method_sig_keys` compares them, by the type each
C alias names on this host (`_concrete_sig_type`: `Cint` and `Int32` are one
type, `Clong` and `Clonglong` one on LP64). A signature one factory has stays
its plain constructor, so a class with no collision keeps its text. A
signature several factories share is none of theirs: each is `tagged`, and
its constructor takes `::Base.Val{:<factory>}` first, so the caller names the
factory and the bare call is a `MethodError` listing them. A factory listed
twice (one function, two DWARF entries) is one entry, the first.

`call_args` are the arguments' names, `passed` what the body gives the factory
for each: a `double` that takes any real number is converted first.
"""
function _factory_ctor_plan(factories, julia_name::Function; is_enum = _ -> false)
    entries = NamedTuple{(:factory, :sig_parts, :call_args, :key, :types),
                         Tuple{String,Vector{String},Vector{String},String,Vector{String}}}[]
    seen = Set{Tuple{String,String}}()
    for fac_func in factories
        fac_jl = julia_name(String(fac_func["name"]), String(get(fac_func, "mangled", "")))
        sig_parts  = String[]
        call_args  = String[]
        types      = String[]
        used_names = Set{String}()
        for (i, p) in enumerate(get(fac_func, "parameters", Any[]))
            # The constructor's body calls the factory and `finalizer` by
            # name, so an argument takes neither name.
            p_nm = _argument_name(make_cpp_identifier(get(p, "name", "arg$(i)")), i;
                                  avoid = (fac_jl, "finalizer"))
            while p_nm in used_names; p_nm = "$(p_nm)_$(i)"; end
            push!(used_names, p_nm)
            p_jt = _reference_to_pointer_type(String(get(p, "julia_type", "Any")), String(get(p, "c_type", "")))
            push!(sig_parts, "$p_nm::$p_jt")
            push!(call_args, p_nm)
            push!(types, _concrete_sig_type(p_jt))
        end
        key = join(types, ",")
        (fac_jl, key) in seen && continue
        push!(seen, (fac_jl, key))
        push!(entries, (factory = fac_jl, sig_parts = sig_parts, call_args = call_args, key = key, types = types))
    end
    sharers = Dict{String,Int}()
    for e in entries
        sharers[e.key] = get(sharers, e.key, 0) + 1
    end
    # A `double` or `float` takes any real number no factory beside it takes there
    # (`_real_levels`). A tagged one stands beside those of its own name alone; a plain
    # one beside every factory, so arguments that several share stay a `MethodError`.
    beside(e, o) = length(o.types) == length(e.types) && (sharers[e.key] == 1 || (sharers[o.key] > 1 && o.factory == e.factory))
    kinds(e) = Symbol[_real_kind(t; is_enum) for t in e.types]
    return [begin
        levels = _real_levels([kinds(o) for o in entries if beside(e, o)])
        relaxed = [levels[i] !== nothing && _real_kind(e.types[i]) in (:Float32, :Float64) for i in eachindex(e.types)]
        ctype(i) = String(last(split(e.sig_parts[i], "::"; limit = 2)))
        (factory = e.factory,
         sig_parts = String[relaxed[i] ? "$(e.call_args[i])::$(_real_param_spelling(ctype(i), levels[i]))" : e.sig_parts[i]
                            for i in eachindex(e.types)],
         call_args = e.call_args,
         passed = String[relaxed[i] ? _integer_arg_conversion(ctype(i), e.call_args[i]) : e.call_args[i] for i in eachindex(e.types)],
         tagged = sharers[e.key] > 1)
    end for e in entries]
end

"""
    _factory_ctor_doc(cls_nm, plan) -> String

The lines a factory class's docstring adds when factories share a signature
(`_factory_ctor_plan`): how to call each of them. Empty when none is tagged,
so a class with no collision keeps its docstring.
"""
function _factory_ctor_doc(cls_nm::AbstractString, plan)::String
    tagged = sort!([e for e in plan if e.tagged]; by = e -> e.factory)
    isempty(tagged) && return ""
    lines = String["",
                   "",
                   "Factories that take the same argument types are called by name, never",
                   "positionally (`$cls_nm(args...)` with those types is a `MethodError`):",
                   ""]
    for e in tagged
        args = join(["Val(:$(e.factory))"; e.call_args], ", ")
        push!(lines, "- `$cls_nm($args)` calls `$(e.factory)`")
    end
    return join(lines, "\n")
end

"""
    _idiomatic_early_type(cls_nm, deleter_doc; factory_doc = "") -> String

The type of a factory class (the idiomatic wrapper) that a record's field
names, without its constructors. `struct Cage { Animal *pet; }` emits
`pet::Ptr{Animal}`, which Julia resolves when `Cage` is defined, while the
factory class's type came after every record: the module failed to load
(`UndefVarError: Animal`). The type's one field is `handle::Ptr{Cvoid}`, so it
names nothing and can precede every record. Its constructors cannot: their
argument types are evaluated where they are defined, and a factory may take a
record by value or by pointer, the holder included, or another factory class.
So they are outer constructors in the idiomatic section, after every type, and
reach `new` through the one inner constructor here, which only stores the
handle; they attach the finalizer as the inner ones do. A class no field names
keeps its inner constructors, so its text does not change. `factory_doc` is
what `_factory_ctor_doc` adds to the docstring.
"""
function _idiomatic_early_type(cls_nm::AbstractString, deleter_doc::AbstractString;
                               factory_doc::AbstractString = "")::String
    return """
    \"\"\"
        $cls_nm

    Idiomatic Julia wrapper for C++ class `$cls_nm`.
    Memory is automatically managed: when Julia's GC collects this object,
    its finalizer $deleter_doc.$factory_doc
    \"\"\"
    mutable struct $cls_nm
        handle::Ptr{Cvoid}
        # Stores the handle and nothing else: the constructors, in the
        # idiomatic section, call the factory and attach the finalizer.
        $cls_nm(::Base.Val{:_rb_adopt}, handle::Ptr{Cvoid}) = new(handle)
    end

    """
end

# Every name the generator derives reads one plan of its functions'
# (`with_function_names`, `_function_name_plan`) and one of its types'
# (`with_type_names`, `_type_name_plan`), and every record it looks up one
# index of its records (`with_generator_scope`).
function generate_introspective_module_cpp(config::RepliBuildConfig, lib_path::String,
                                      metadata, module_name::String,
                                      registry::TypeRegistry, generate_docs::Bool,
                                      thunks_lib_path::String="";
                                      aot_stage::Union{Nothing,Function}=nothing,
                                      emitted_facts::Union{Nothing,AbstractDict}=nothing)
    return with_type_names(metadata, :cpp) do
        with_generator_scope(metadata) do
            _generate_introspective_module_cpp(config, lib_path, metadata, module_name, registry,
                                               generate_docs, thunks_lib_path;
                                               aot_stage = aot_stage, emitted_facts = emitted_facts)
        end
    end
end

function _generate_introspective_module_cpp(config::RepliBuildConfig, lib_path::String,
                                      metadata, module_name::String,
                                      registry::TypeRegistry, generate_docs::Bool,
                                      thunks_lib_path::String="";
                                      aot_stage::Union{Nothing,Function}=nothing,
                                      emitted_facts::Union{Nothing,AbstractDict}=nothing)

    # Track exported symbols
    exports = String[]

    # Header with metadata
    header = """
    # Auto-generated Julia wrapper for $(config.project.name)
    # Generated: $(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))
    # Generator: RepliBuild Wrapper (Introspective: DWARF metadata)
    # Library: $(basename(lib_path))
    # Metadata: compilation_metadata.json

    module $module_name
    
    const Cintptr_t = Int
    const Cuintptr_t = UInt

    using Libdl
    import RepliBuild  # build-identity check: RepliBuild.SHA + pkgversion
    import Base: unsafe_convert

    # Resolve the library next to this file first: build artifacts travel as a
    # unit (wrapper + .so side by side, e.g. in ~/.replibuild/builds/<hash>/),
    # so the sibling copy is the one that belongs to this wrapper. The
    # generation-time absolute path is only a fallback — shared dirs like
    # ~/.replibuild/registry/julia/ get overwritten by later builds, stranding
    # any wrapper that baked them in.
    #
    # `repr` supplies the quotes AND the escaping. Hand-quoting as `\"\$(path)\"`
    # emits the path's own backslashes raw into generated Julia source, so on
    # Windows every wrapper baked `C:\\Users\\...` and failed to parse at `\\U`
    # ("invalid unicode escape sequence") — the generated module could not be
    # loaded at all. A path is data; it has to be escaped for the language it is
    # being written into, not concatenated into it.
    const LIBRARY_PATH = let baked = $(repr(abspath(lib_path)))
        # `directory` is this directory, unless a rebuild is replacing the set
        # while this file is being loaded.
        sibling = Base.joinpath($(OutputSets.LOOKUP), Base.basename(baked))
        Base.isfile(sibling) ? sibling : baked
    end
    const THUNKS_LIBRARY_PATH = let baked = $(repr(thunks_lib_path))
        sibling = Base.isempty(baked) ? \"\" : Base.joinpath(Base.dirname(LIBRARY_PATH), Base.basename(baked))
        !Base.isempty(sibling) && Base.isfile(sibling) ? sibling : baked
    end

    # Verify library exists
    if !Base.isfile(LIBRARY_PATH)
        Base.error("Library not found: \$LIBRARY_PATH (no sibling copy in \$(@__DIR__) either)")
    end

    $(_libc_free_block(lib_path))
    # ── Build identity ────────────────────────────────────────────────────────
    # This wrapper is portable SOURCE, but its contents are a snapshot of ONE
    # compilation: struct field offsets, blob byte sizes, enum values and the
    # sliced IR all come from the library named below. Point it at a different
    # build — a JLL, a distro package, a rebuild with different flags — and
    # nothing fails loudly; it just reads the wrong offsets. So the identity of
    # the library it was generated against travels with it.
    #
    # Identity is the SHA-256 of the library file, not its GNU build ID. A build
    # ID only exists if the linker was asked for one, which RepliBuild never
    # does; a file hash needs no linker flag and is identical to the C bucket's.
    const BUILD_TARGET = \"$(Sys.MACHINE)\"
    const BUILD_GENERATOR = \"$(pkgversion(@__MODULE__) === nothing ? "" : pkgversion(@__MODULE__))\"
    const LIBRARY_SHA = \"$(_library_sha256(lib_path))\"

    \"\"\"
    Warn if this wrapper has drifted from what it was generated against.

    Two drifts, checked separately because they fail independently:

      * the LIBRARY changed under a wrapper that was not regenerated — struct
        offsets, enum values, blob sizes and any sliced IR go stale against the
        new binary;
      * the GENERATOR moved on under a library that did not — the wrapper is
        stale against RepliBuild's current codegen even though the .so matches.

    The file hash sees the first and is blind to the second; the version stamp
    is the reverse. Neither subsumes the other.

    Only warnings: a rebuild of the same source is usually fine, and refusing to
    load would break legitimate workflows. But layout drift is silent and
    unrecoverable at the call site, so the user gets told once.
    \"\"\"
    function _check_build_identity()
        if !Base.isempty(LIBRARY_SHA)
            actual = try
                Base.bytes2hex(Base.open(RepliBuild.SHA.sha256, LIBRARY_PATH))
            catch
                \"\"                                   # unreadable: nothing to compare
            end
            if !Base.isempty(actual) && actual != LIBRARY_SHA
                @warn \"\"\"
                $(module_name): the library loaded is NOT the build this wrapper was generated from.
                Struct layouts, enum values, blob sizes and any sliced IR in this wrapper are a
                snapshot of the original build; a mismatch can read wrong offsets with no error.
                Regenerate the wrapper against this library if the two are not known-compatible.\"\"\" *
                \"\\n  expected sha256: \$LIBRARY_SHA\\n  actual sha256:   \$actual\\n  library:         \$LIBRARY_PATH\" *
                \"\\n  generated for:   \$BUILD_TARGET by RepliBuild v\$BUILD_GENERATOR\"
            end
        end
        if !Base.isempty(BUILD_GENERATOR)
            running = try
                Base.string(Base.pkgversion(RepliBuild))
            catch
                \"\"                                   # RepliBuild absent: skip
            end
            if !Base.isempty(running) && running != BUILD_GENERATOR
                @warn \"\"\"
                $(module_name): this wrapper was generated by a different RepliBuild than the one loaded.
                The library itself may be fine — but codegen (struct layout, dispatch tiers, ABI
                handling) can have changed since, leaving this wrapper stale. Run wrap() again;
                a fix in what build() extracts also needs build(toml; clean=true) first.\"\"\" *
                \"\\n  wrapper generated by: RepliBuild v\$BUILD_GENERATOR\\n  currently loaded:     RepliBuild v\$running\"
            end
        end
        return nothing
    end

    # Flush C stdout so printf output appears immediately in the Julia REPL
    @inline _flush_cstdout() = ccall(:fflush, Cint, (Ptr{Cvoid},), C_NULL)

    """

    # Track if JIT is required (for virtual methods or complex ABI)
    requires_jit = false

    # Metadata section
    compiler_info = get(metadata, "compiler_info", Dict())
    lto_name = config.project.name
    lto_ir_block = config.link.enable_lto ? """
    # LTO: load LLVM bitcode at module parse time for Base.llvmcall zero-cost dispatch
    # Using bitcode (.bc) is significantly faster for Julia to parse than text IR (.ll)
    const LTO_IR_PATH = joinpath(@__DIR__, "$(lto_name)_lto.bc")
    const LTO_IR = isfile(LTO_IR_PATH) ? read(LTO_IR_PATH) : UInt8[]
    const THUNKS_LTO_IR_PATH = joinpath(@__DIR__, "$(lto_name)_thunks_lto.bc")
    const THUNKS_LTO_IR = isfile(THUNKS_LTO_IR_PATH) ? read(THUNKS_LTO_IR_PATH) : UInt8[]

    """ : """
    const LTO_IR = ""  # LTO disabled for this build
    const THUNKS_LTO_IR = ""

    """
    metadata_section = """
    # =============================================================================
    # Compilation Metadata
    # =============================================================================

    const METADATA = Dict(
        "llvm_version" => "$(get(compiler_info, "llvm_version", "unknown"))",
        "clang_version" => "$(get(compiler_info, "clang_version", "unknown"))",
        "optimization" => "$(get(compiler_info, "optimization_level", "unknown"))",
        "target_triple" => "$(get(compiler_info, "target_triple", "unknown"))",
        "function_count" => $(get(metadata, "function_count", 0)),
        "generated_at" => "$(get(metadata, "timestamp", "unknown"))"
    )

    """ * lto_ir_block

    # Extract metadata
    functions = metadata["functions"]
    # A virtual member whose call the vtable op does not carry has a function
    # of the build's forced unit making that call (`virtual_dispatch`,
    # `Compiler._virtual_dispatch_plan`): the wrapper binds the member's name
    # to it, so it is named by the member's symbol (`_NAME_SYMBOL_OF`), and
    # the member's own row, which calls its symbol and so runs the class's
    # own version whatever the object is, is left out (`virtual_shadowed`).
    empty!(_NAME_SYMBOL_OF)
    # A virtual destructor's function is the same (`ends`): `delete p` and
    # `p->~X()` (`Compiler._virtual_destructor_plan`).
    virtual_shadowed = Set{String}()
    virtual_ends = Dict{String,String}()       # destructor symbol => the function making its call
    for f in functions
        vd = get(f, "virtual_dispatch", nothing)
        vd isa AbstractDict || continue
        of = String(get(vd, "of", ""))
        isempty(of) && continue
        _NAME_SYMBOL_OF[String(get(f, "mangled", ""))] = of
        push!(virtual_shadowed, of)
        haskey(vd, "ends") && (virtual_ends[of] = String(get(f, "mangled", "")))
    end
    dwarf_structs = get(metadata, "struct_definitions", Dict())
    # By-value record facts the thunk generator reads too (see the Tier-2
    # branch below). Absent from metadata built before it existed: every
    # record outside `struct_definitions` is then untypable, which traps.
    record_abi = get(metadata, "record_abi", Dict{String,Any}())
    # What the build's compiler said about each type that crosses by value
    # through an address (`Builder/OwnershipUnit.jl`). Empty for metadata
    # built before the question was asked, and the wrapper is then what it was.
    own_types = let o = get(metadata, "ownership", nothing)
        t = o isa AbstractDict ? get(o, "types", nothing) : nothing
        t isa AbstractDict ? t : Dict{String,Any}()
    end
    # What makes a smart pointer from one to a derived class (`ConversionsCpp.jl`).
    own_conversions = _served_conversions(metadata)
    # The types the build's compiler said are views of characters, with the
    # function that builds one (`_view_param_plan`).
    own_views = let o = get(metadata, "ownership", nothing)
        v = o isa AbstractDict ? get(o, "views", nothing) : nothing
        # (One whose functions follow a convention this RepliBuild does not
        # know is not acted on. An entry that names none is of the first.)
        served(e) = e isa AbstractDict && Int(get(e, "version", 1)) in StdStrings.VIEW_SERVED
        views = v isa AbstractDict ? v : Dict{String,Any}()
        for k in sort!(String[String(k) for (k, e) in views if !served(e)])
            println("  wrap: C++ `$k` takes no Julia string and is not read into one: the library was built by a RepliBuild whose ",
                    "functions for it follow a convention this one does not serve ($(first(StdStrings.VIEW_SERVED)) to ",
                    "$(last(StdStrings.VIEW_SERVED))). Run RepliBuild.build again")
        end
        all(served, values(views)) ? views : filter(p -> served(last(p)), views)
    end
    # The types the build's compiler said are views of elements, and the ones
    # it asked about and said are none (`ViewsCpp.jl`).
    (own_elem_views, own_not_elem_views) = let o = get(metadata, "ownership", nothing)
        o isa AbstractDict ? (get(o, "element_views", Dict{String,Any}()), get(o, "not_element_views", Any[])) :
                             (Dict{String,Any}(), Any[])
    end
    # The types the build's compiler said are contiguous arrays, with the two
    # functions that build one and read one (`_array_plan`), and the ones it
    # asked about and said are none.
    own_arrays = let o = get(metadata, "ownership", nothing)
        v = o isa AbstractDict ? get(o, "arrays", nothing) : nothing
        v isa AbstractDict ? v : Dict{String,Any}()
    end
    own_not_arrays = let o = get(metadata, "ownership", nothing)
        v = o isa AbstractDict ? get(o, "not_arrays", nothing) : nothing
        v isa AbstractVector ? v : Any[]
    end
    # The types the build's compiler said are fixed arrays (`_fixed_type_plan`),
    # and the ones it asked about and said are none.
    own_fixed = let o = get(metadata, "ownership", nothing)
        v = o isa AbstractDict ? get(o, "fixed_arrays", nothing) : nothing
        v isa AbstractDict ? v : Dict{String,Any}()
    end
    own_not_fixed = let o = get(metadata, "ownership", nothing)
        v = o isa AbstractDict ? get(o, "not_fixed_arrays", nothing) : nothing
        v isa AbstractVector ? v : Any[]
    end
    # The types the build's compiler said are a pair or a tuple of plain data
    # (`_tuple_plan`), and the ones it asked about and said are none.
    (own_tuples, own_not_tuples) = let o = get(metadata, "ownership", nothing)
        (v, n) = o isa AbstractDict ? (get(o, "tuples", nothing), get(o, "not_tuples", nothing)) : (nothing, nothing)
        (v isa AbstractDict ? v : Dict{String,Any}(), n isa AbstractVector ? n : Any[])
    end
    # The types the build's compiler said are lists of initial values
    # (`_list_plan`), and the ones it asked about and said are none.
    own_lists = let o = get(metadata, "ownership", nothing)
        v = o isa AbstractDict ? get(o, "lists", nothing) : nothing
        v isa AbstractDict ? v : Dict{String,Any}()
    end
    # ...and the classes only such a list holds, with how one is copied and ended.
    own_elements = let o = get(metadata, "ownership", nothing)
        v = o isa AbstractDict ? get(o, "elements", nothing) : nothing
        v isa AbstractDict ? v : Dict{String,Any}()
    end
    # The types the build's compiler said are any other container, with the three
    # functions that read, build and assign one (`_container_plan`), what is inside
    # them, and the ones it asked about and said are none.
    (own_containers, own_parts, own_not_containers) = let o = get(metadata, "ownership", nothing)
        got(k, T, none) = (v = o isa AbstractDict ? get(o, k, nothing) : nothing; v isa T ? v : none)
        (got("containers", AbstractDict, Dict{String,Any}()), got("parts", AbstractDict, Dict{String,Any}()),
         got("not_containers", AbstractVector, Any[]))
    end
    # ...and what the members of the library's records are (`_members_section`).
    own_member_types = let o = get(metadata, "ownership", nothing)
        v = o isa AbstractDict ? get(o, "members", nothing) : nothing
        v isa AbstractDict ? v : Dict{String,Any}()
    end
    # The types the build's compiler said are text beside `std::string`
    # (`TextsCpp.jl`), and the ones it asked about and said are none.
    (own_texts, own_not_texts) = let o = get(metadata, "ownership", nothing)
        o isa AbstractDict ? (get(o, "texts", Dict{String,Any}()), get(o, "not_texts", Any[])) : (Dict{String,Any}(), Any[])
    end
    own_not_lists = let o = get(metadata, "ownership", nothing)
        v = o isa AbstractDict ? get(o, "not_lists", nothing) : nothing
        v isa AbstractVector ? v : Any[]
    end
    # The standard streams the build compiled functions for, why any is not
    # taken, and the types named like one (`StreamsCpp.jl`).
    (stream_plans, stream_refusals) = _stream_plans(get(metadata, "ownership", nothing))
    own_not_streams = let o = get(metadata, "ownership", nothing)
        v = o isa AbstractDict ? get(o, "not_streams", nothing) : nothing
        v isa AbstractVector ? v : Any[]
    end
    # Whether the build asked at all, and why it has no answer for a type
    # (`skipped`): what a wrapper says beside a return it cannot hold.
    ownership_asked = haskey(metadata, "ownership")
    own_skipped = Dict{String,String}()
    let o = get(metadata, "ownership", nothing)
        for row in (o isa AbstractDict ? get(o, "skipped", Any[]) : Any[])
            row isa AbstractDict || continue
            own_skipped[String(get(row, "key", ""))] = String(get(row, "reason", ""))
        end
    end
    unheld_returns = String[]
    views_plans = Dict{Int,Any}()       # the arrays, views and lists of views of characters the text names (`_views_chunk`)
    # How each class's by-value temporary is made, the table the thunk
    # generator builds too: a class no temporary can be made for traps here
    # (`thunk_crossings`), where the thunk generator emits no thunk.
    class_raii = JLCSIRGenerator._collect_class_raii(metadata)

    # Struct definitions
    # Collect all struct names from DWARF (excluding enums which have __enum__ prefix)
    struct_types = _struct_type_names(dwarf_structs)

    # The STL screen, asked with the record's definition: a record whose
    # `scope` is outside the standard library is never STL-internal, whatever
    # its bare name (TypesCpp._is_stl_internal_record).
    _stl_internal(n) = _is_stl_internal_record(String(n), dwarf_structs)

    # Types an earlier library of the graph owns (TypeImports.jl): the pre-pass
    # gave their entries the owner's body for every reader of layouts, and
    # nothing in this wrapper defines them. Each emission loop below asks.
    _imported(k) = !_emits_type(k, get(dwarf_structs, k, nothing))
    imported_jl_names = Set{String}(_imported_type_names(dwarf_structs, _sanitize_cpp_type_name))
    # `__init__` checks the owners' manifests when there are any.
    _imports_init = isempty(imported_jl_names) ? "" : "\n_check_type_imports()"

    # =============================================================================
    # AUTOMATIC FINALIZER GENERATION (Memory Safety)
    # =============================================================================

    # 1. Scan for Deleters: what a finalizer that owns an `X*` calls to free it.
    #
    #   * The library's deleter function for X: no receiver (a free function or
    #     a static member), one `X*` parameter, a name that says delete, destroy
    #     or free. The library allocated the object, so its deleter knows how.
    #   * Else, for a class with a deleting destructor (D0), C++ `delete`: a
    #     call through the object's vtable the build's compiler made
    #     (`virtual_ends`; without one, any other function of the build that
    #     is `delete p`). X's own D0 by its symbol is `delete` only for an
    #     object that is exactly an X, so it stands in where the build has no
    #     such function, and never for an abstract X, whose D0 is a trap.
    #
    # A class with neither has no entry, so no `Managed<X>` and no `<f>_safe`.
    # Its other destructors (D1, D2) end the object's lifetime and leave its
    # storage allocated: a finalizer built on one leaked every object, and the
    # first destructor in metadata order was D2 for every class without a
    # virtual destructor (85 Managed types across the Hub, 2026-10-26). A
    # method with a receiver is never a deleter: imgui's `ManagedImDrawList`
    # called `ImDrawList::_ClearFreeMemory()`, whose one parameter is `this`,
    # and it frees the list's buffers, not the list. A static member is one:
    # tinyxml2's `XMLNode::DeleteNode(XMLNode*)` returns a node to its pool.
    # Several candidates for one class: the smallest mangled name.
    deleters = Dict{String, String}()          # struct_name -> what it calls, demangled
    deleters_mangled = Dict{String, String}()  # struct_name -> mangled symbol
    deleting_dtors = Set{String}()             # struct_names whose deleter is their D0

    deleter_fns = Dict{String, Any}()          # struct_name -> deleter function
    d0_funcs = Dict{String, Any}()             # struct_name -> deleting destructor
    _take_smallest!(d, k, func) =
        (haskey(d, k) && d[k]["mangled"] <= func["mangled"]) || (d[k] = func)

    for func in functions
        f_name = func["name"]
        demangled = func["demangled"]
        params = func["parameters"]

        # A DESTRUCTOR names its own class, and that is authoritative — it does
        # NOT depend on DWARF having supplied the `this` parameter. This scan
        # used to infer the class from `params[1]::Ptr{X}`, so when DWARF
        # stopped describing `this` for destructors the table silently
        # collapsed and every `Managed`/finalizer built on it vanished:
        # box2d 30 Managed types → 1, tinyxml2 11 → 2, llamacpp 127 → 18,
        # measured 2026-08-13 on the first rebuild since July. Same underlying
        # fact as the receiver gate (`_cpp_this_param`): a destructor has a
        # receiver by definition, so read the class, not the argument shape.
        #
        # The key must be a member of `struct_types` — that was the old
        # invariant (it came from a `Ptr{X}` whose `X` was checked) and the
        # rest of the emitter relies on it — so try each spelling and key on
        # whichever one actually matched.
        if contains(demangled, "~")
            (endswith(func["mangled"], "D0Ev") && !haskey(func, "virtual_dispatch")) || continue
            cls = String(get(func, "class", ""))
            if !isempty(cls)
                inner = _cpp_innermost_scope(cls)
                sname = inner in struct_types ? inner :
                        cls   in struct_types ? cls   :
                        let s = _sanitize_cpp_type_name(inner)
                            s in struct_types ? s : ""
                        end
                isempty(sname) || _imported(sname) || _take_smallest!(d0_funcs, sname, func)
            end
            continue
        end

        # `_has_receiver` is the receiver gate the thunks use: a method whose
        # declaration DIE left `this` out of `parameters` still has one.
        length(params) == 1 || continue
        JLCSIRGenerator.FunctionGen._has_receiver(func, dwarf_structs) && continue
        arg_type = params[1]["julia_type"]
        (startswith(arg_type, "Ptr{") && endswith(arg_type, "}")) || continue
        struct_name = arg_type[5:end-1]
        struct_name in struct_types || continue
        _imported(struct_name) && continue
        lower_name = lowercase(f_name)
        (contains(lower_name, "delete") || contains(lower_name, "destroy") ||
         contains(lower_name, "free")) || continue
        _take_smallest!(deleter_fns, struct_name, func)
    end
    for (s, func) in deleter_fns
        deleters[s] = func["demangled"]
        deleters_mangled[s] = func["mangled"]
    end
    heap_meta = get(metadata, "heap_constructors", nothing)
    heap_meta isa AbstractDict || (heap_meta = Dict{String,Any}())
    # What ends an object whose virtual functions are Julia's, for a class
    # Julia can implement (VirtualOverrides.jl).
    (override_classes, override_skipped) = _override_classes(metadata, struct_types, _imported)
    static_deletes = String[]                  # classes whose D0 is called by its symbol
    for (s, func) in d0_funcs
        haskey(deleters, s) && continue
        d0 = String(func["mangled"])
        ends = get(virtual_ends, d0, nothing)
        # Metadata from before the build made these calls has others that are
        # `delete p` of a class with a virtual destructor: the one for an
        # object made with `new`, and an override class's.
        ends === nothing && (ends = get(get(heap_meta, "deleters", Dict{String,Any}()), s, nothing))
        if ends === nothing && haskey(override_classes, s) && override_classes[s]["ends_any"] == true
            ends = override_classes[s]["end_symbol"]
        end
        if ends === nothing
            isempty(_pure_virtuals_left(String(get(func, "class", "")), record_abi)) || continue
            ends = d0
            push!(static_deletes, s)
        end
        deleters[s] = func["demangled"]
        deleters_mangled[s] = String(ends)
        push!(deleting_dtors, s)
    end
    # 3. Else the `delete` the build compiled for a class it makes with `new`
    #    (`heap_constructors.deleters`: `replibuild_force::del<X>`, C++
    #    `delete` through the class's own `operator delete`), for a class with
    #    a destructor that is not virtual, which has no deleting destructor.
    #    Not where only the class's implicit constructor gave it one and Julia
    #    can implement the class: a `delete` through a base with no virtual
    #    destructor may be the wrong one, and its owning type takes no pointer.
    implicit_made = Set{String}(String(get(r, "class", "")) for r in get(heap_meta, "bound", Any[])
                                if r isa AbstractDict && get(r, "implicit", false) == true)
    for (cls, sym) in sort!(collect(get(heap_meta, "deleters", Dict{String,Any}())); by = first)
        cls = String(cls)
        (cls in implicit_made && haskey(override_classes, cls) && override_classes[cls]["ends_any"] != true) && continue
        (cls in struct_types && !_imported(cls) && !haskey(deleters, cls)) || continue
        deleters[cls] = "delete"
        deleters_mangled[cls] = String(sym)
        push!(deleting_dtors, cls)
    end
    # 4. Else what ends an object whose virtual functions are Julia's.
    override_only = Set{String}()              # classes with no deleter of their own
    for cls in sort!(collect(keys(override_classes)))
        haskey(deleters, cls) && continue
        deleters[cls] = "delete"
        deleters_mangled[cls] = String(override_classes[cls]["end_symbol"])
        push!(deleting_dtors, cls)
        push!(override_only, cls)
    end
    override_late = String[]                   # owning types that follow a factory class's struct

    # =============================================================================
    # IDIOMATIC CLASS WRAPPER PREPARATION
    # =============================================================================

    # The struct_types key a type spelling names, or `nothing`, and the one a
    # base entry of class `key` names (`_base_struct_key` in Utils/Surface.jl,
    # which the `surface_types_only` walk asks too). A base that names another
    # C++ type than its key is reported (`foreign_bases`).
    record_names = _RecordNames(struct_types)
    _struct_key(t::AbstractString) = Wrapper._struct_key(record_names, t)
    foreign_bases = Dict{String,Vector{String}}()   # class key -> base spellings
    function _base_struct_key(base, key)
        r = Wrapper._base_struct_key(record_names, base, key, dwarf_structs)
        if r.other !== nothing
            v = get!(() -> String[], foreign_bases, String(key))
            r.other in v || push!(v, r.other)
        end
        return r.key
    end
    # A base whose spelling names a key that is another type: its members are
    # not this class's, and its key is no dependency.
    _base_names_other_type(base, key) =
        _struct_key(replace(String(get(base, "type", "")), r"^(class|struct)\s+" => "")) !== nothing &&
        _base_struct_key(base, key) === nothing
    function _base_keys(key)
        found = String[]
        for base in get(get(dwarf_structs, key, Dict{String,Any}()), "base_classes", Any[])
            base isa AbstractDict || continue
            b = _base_struct_key(base, key)
            b === nothing || push!(found, b)
        end
        return found
    end
    # The emitted bases a class begins with: each non-virtual base at offset 0,
    # and its own, a pointer to which is the object's own address.
    function _primary_bases(key)
        out = String[]
        cur = key
        seen = Set{String}()
        while haskey(dwarf_structs, cur) && !(cur in seen)
            push!(seen, cur)
            nxt = nothing
            for base in get(dwarf_structs[cur], "base_classes", Any[])
                base isa AbstractDict || continue
                get(base, "virtual", false) == true && continue
                off = get(base, "offset", 0)
                (off isa Integer && Int(off) == 0) || continue
                # A base no key names, or whose key is another type of its
                # name (`_base_struct_key`), gets no conversion.
                b = _base_struct_key(base, cur)
                b === nothing && continue
                push!(out, _sanitize_cpp_type_name(b))
                nxt = b
                break
            end
            nxt === nothing && break
            cur = nxt
        end
        return out
    end
    _derives_from(d, b, seen = Set{String}()) =
        !(d in seen) && (push!(seen, d); any(x -> x == b || _derives_from(x, b, seen), _base_keys(d)))

    # Classes something in this library derives from: a factory class is
    # never made of one (a deleting destructor called by its symbol runs only
    # its own class's destructor on an object of a subclass).
    has_subclass = Set{String}()
    for key in keys(dwarf_structs)
        union!(has_subclass, _base_keys(key))
    end
    # ...and in every other library of the graph (`_graph_subclassed`), or a
    # class `surface_types_only` dropped (`_apply_surface_type_filter!`):
    # either breaks the direct D0 call the same way.
    for n in get(metadata, "graph_subclassed", String[])
        k = _struct_key(replace(String(n), r"^(class|struct)\s+" => ""))
        k === nothing || push!(has_subclass, k)
    end
    let names = sort!(String[s for s in static_deletes if s in has_subclass]),
        unbound = _unbound_destructors(metadata)
        isempty(names) || println("  wrap: $(length(names)) class(es) others derive from are deleted by their own destructor, ",
                                  "which skips a derived object's: ",
                                  join((unbound === nothing ? s : "$s ($(get(unbound, String(d0_funcs[s]["mangled"]), "no call through the vtable")))"
                                        for s in first(names, 8)), ", "),
                                  length(names) > 8 ? ", …" : "",
                                  unbound === nothing ? ". Rebuild the package for the call C++ makes" : "")
    end

    # The struct a function's pointer return names, or `nothing`.
    function _returned_key(func)
        ret = func["return_type"]
        ret_julia = String(get(ret, "julia_type", ""))
        if startswith(ret_julia, "Ptr{") && endswith(ret_julia, "}") && ret_julia != "Ptr{Cvoid}"
            k = _struct_key(ret_julia[5:end-1])
            k === nothing || return k
        end
        ret_c = String(get(ret, "c_type", ""))
        endswith(ret_c, "*") || return nothing
        base_c = replace(strip(ret_c[1:end-1]), r"^(const\s+|struct\s+|class\s+)+" => "")
        base_c = replace(base_c, r"\s+" => "")
        return isempty(base_c) || base_c == "void" ? nothing : _struct_key(base_c)
    end

    # Collect factory functions: free functions named create_/new_/make_/alloc_/init_/build_
    # that return a pointer to a known class. The class is the one that pointer
    # names, or the class the factory's name names when that class is the
    # returned one or derives from it (`create_circle()` returning `Shape*`). A
    # name never makes a class of its own: read first, `make_rect_nx` made a
    # struct `RectNx`, and a name that named an unrelated class gave the object
    # that class's finalizer.
    factory_prefixes = ("create_", "new_", "make_", "alloc_", "init_", "build_")
    factory_funcs = Dict{String, Vector{Any}}()  # struct_types key -> [func_info, ...]
    for func in functions
        (get(func, "is_method", false) || haskey(func, "counted")) && continue     # (an array is no object made)
        f_name = func["name"]
        i = findfirst(p -> startswith(lowercase(f_name), p), factory_prefixes)
        i === nothing && continue
        returned = _returned_key(func)
        returned === nothing && continue
        # Snake case to CamelCase: create_dense_matrix -> DenseMatrix
        suffix = f_name[length(factory_prefixes[i])+1:end]
        named = isempty(suffix) ? nothing : _struct_key(join(uppercasefirst.(split(suffix, "_"))))
        cls = named !== nothing && (named == returned || _derives_from(named, returned)) ? named : returned
        push!(get!(factory_funcs, cls, Any[]), func)
    end

    # Collect C++ constructors: is_method=true AND func_name == class_name
    class_constructors = Dict{String, Vector{Any}}()  # class_name -> [ctor_func_info, ...]
    for func in functions
        is_m   = get(func, "is_method", false)
        cls_nm = get(func, "class", "")
        is_m && !isempty(cls_nm) && func["name"] == cls_nm || continue
        safe_cls = _sanitize_cpp_type_name(cls_nm)
        push!(get!(class_constructors, safe_cls, Any[]), func)
    end

    # Collect non-constructor, non-destructor instance methods
    class_methods = Dict{String, Vector{Any}}()  # class_name -> [method_func_info, ...]
    for func in functions
        is_m   = get(func, "is_method", false)
        cls_nm = get(func, "class", "")
        is_m && !isempty(cls_nm) || continue
        func["name"] == cls_nm   && continue  # skip constructors
        contains(func["demangled"], "~") && continue  # skip destructors
        safe_cls = _sanitize_cpp_type_name(cls_nm)
        push!(get!(class_methods, safe_cls, Any[]), func)
    end

    # Classes whose only destructor in the library is the deleting one (D0):
    # an implicit virtual destructor at -O2 leaves no D1/D2 (Bullet's
    # `btBoxShape`, 2026-11-14). Their `<X>_delete_<X>` is the only destructor
    # binding, and its docstring says so; the wrap report names them.
    d0_only_classes = Set{String}()
    let variants = Dict{String,Tuple{Set{Char},String}}()
        for func in functions
            m = String(get(func, "mangled", ""))
            g = _dtor_variant_group(m)
            g === nothing && continue
            entry = get!(variants, g, (Set{Char}(), String(get(func, "class", ""))))
            push!(entry[1], m[end - 2])              # the digit of `D0Ev`/`D1Ev`/`D2Ev`
        end
        for (_, (seen, cls)) in variants
            seen == Set(['0']) && !isempty(cls) && push!(d0_only_classes, cls)
        end
    end
    if !isempty(d0_only_classes)
        names = sort!(collect(d0_only_classes))
        println("  wrap: $(length(names)) class(es) whose only destructor is the deleting one (D0), ",
                "bound as <X>_delete_<X>, which frees the object: ", join(first(names, 8), ", "),
                length(names) > 8 ? ", …" : "")
    end
    _report_inline_constructors(get(metadata, "inline_constructors", nothing);
                                graph = config.graph !== nothing)
    _report_inline_constructors(get(metadata, "inline_methods", nothing); what = "member function",
                                graph = config.graph !== nothing)
    _report_vtable_methods(get(metadata, "vtable_methods", nothing))
    let bound = [r for r in get(get(metadata, "default_arguments", Dict{String,Any}()), "bound", Any[])
                 if r isa AbstractDict && get(r, "emitted", false) == true && get(r, "virtual", false) != true &&
                    get(r, "inlined", false) != true]
        isempty(bound) || println("  wrap: $(length(bound)) call(s) with default arguments left out, of ",
                                  "$(length(unique(String[String(r["symbol"]) for r in bound]))) function(s), bound under the functions' own names")
    end

    # Helper: sanitize a raw function name to the Julia identifier used in wrappers.
    # Proxies and deleters REFERENCE names the main loop defines, so this must be
    # the main loop's derivation, not a shorter copy of its list.
    # With the symbol, so a `[wrap.rename]` keyed on it reaches the reference.
    _sanitize_julia_fn(name::String, mangled::String = "")::String = _julia_function_name(name, mangled)

    # Determine which classes get full idiomatic wrappers: ≥1 factory function,
    # and a finalizer that frees what the factories return —
    #   1. the library's deleter function for the class, or for the type a
    #      factory returns (`create_circle()` returning `Shape*`, and
    #      `delete_shape(Shape*)`);
    #   2. else the class's deleting destructor, when nothing in the library
    #      derives from the class: it is called directly, so on an object of a
    #      subclass it would run only the class's own destructor.
    # The finalizer calls it by its mangled symbol. Called by Julia name it was
    # `<X>_destroy_<X>`, which D0, D1 and D2 share; dedup kept D2, and every
    # collected object leaked (2026-10-26). A class with neither keeps its raw
    # bindings, as do pure C++ constructor-only classes (no factory): they need
    # operator new and placement new.
    idiomatic_classes = Dict{String, Dict{String,Any}}()  # Julia struct name -> config dict

    for key in sort!(collect(keys(factory_funcs)))
        factories = factory_funcs[key]
        _imported(key) && continue          # the owner's wrapper defines the class
        cls_nm = _sanitize_cpp_type_name(key)
        haskey(idiomatic_classes, cls_nm) && continue
        owner = nothing
        for k in (key, (_returned_key(f) for f in factories)...)
            if haskey(deleters, k) && !(k in deleting_dtors)
                owner = k
                break
            end
        end
        if owner === nothing && key in deleting_dtors && !(key in has_subclass)
            owner = key
        end
        owner === nothing && continue

        idiomatic_classes[cls_nm] = Dict{String,Any}(
            "deleter"      => deleters_mangled[owner],
            "deleter_doc"  => owner in deleting_dtors ?
                "calls `$(deleters[owner])`, the deleting destructor (C++ `delete`)" :
                "calls `$(deleters[owner])`",
            "factories"    => factories,
            "ctors"        => get(class_constructors, cls_nm, Any[]),
        )
    end


    # =============================================================================
    # ENUM GENERATION (from DWARF)
    # =============================================================================

    # The enum section is held back as `_PendingEnum` records and rendered last
    # (`_render_enum_chunks`), once every other top-level name of the wrapper is
    # known: an enumerator that would rebind a record, a function, a global or
    # another enum's member is prefixed with its enum's name there. The text
    # still lands first in the file. Strings in this list are emitted verbatim.
    enum_chunks = _EnumChunk[]
    # Julia (sizeof, alignment) of each DWARF enum as emitted, by emitted name:
    # what a struct field of that enum type is. An alias has its canonical's.
    emitted_enum_layout = Dict{String,Tuple{Int,Int}}()
    # The `@enum X::T` base type `T` of each emitted enum, by emitted name: what
    # a Tier 2 body converts an enum argument to (`_tier2_invoke_args`).
    emitted_enum_base = Dict{String,String}()

    # Extract enums (stored with __enum__ prefix)
    enum_types = filter(k -> startswith(k, "__enum__"), keys(dwarf_structs))

    # Build set of enum names (without prefix) to exclude from struct generation
    enum_names = Set{String}()
    for enum_key in enum_types
        enum_name = replace(enum_key, "__enum__" => "")
        push!(enum_names, enum_name)
    end
    # Raw DWARF names of every record and enum, for `_record_name_as_emitted`.
    emitted_record_names = union(Set{String}(String(k) for k in keys(dwarf_structs)
                                             if !startswith(String(k), "__enum__")),
                                 enum_names)

    if !isempty(enum_types)
        push!(enum_chunks, """
        # =============================================================================
        # Enum Definitions (from DWARF debug info)
        # =============================================================================

        """)

        # Across-enum dedup. Within one @enum the loop below already drops
        # repeated names and values; nothing was watching for the SAME member
        # set arriving twice under two type names.
        #
        # DWARF records a std::map/unordered_map's member typedefs — `key_type`,
        # `value_type`, `mapped_type` — as separate enum types carrying the
        # underlying enum's enumerators verbatim. Emitting both means the later
        # `@enum` rebinds every member name, and Julia permits that silently:
        # after onednn's module loaded, `dnnl_f32` was a `key_type` rather than a
        # `dnnl_data_type_t`, and every ccall expecting the latter raised
        # `MethodError: Cannot convert an object of type key_type`. The module
        # parses, loads, and passes a smoke test that never passes a data type —
        # onednn's 15/15 did exactly that.
        #
        # Identical member sets mean it IS the same enum under another spelling,
        # so alias it. That keeps `key_type` resolvable for anything that
        # references the typedef, without touching the member bindings.
        emitted_enum_sigs = Dict{Vector{Pair{String,Any}},String}()

        for enum_key in sort(collect(enum_types))
            # Sanitize so the emitted `@enum` name matches every field/param
            # reference (those already route through _sanitize_cpp_type_name) and
            # never collides with a Base binding like `Type`.
            enum_name = _sanitize_cpp_type_name(replace(enum_key, "__enum__" => ""))
            enum_info = dwarf_structs[enum_key]

            # Get enum metadata
            underlying_type = get(enum_info, "underlying_type", "int")
            julia_underlying = get(enum_info, "julia_type", "Int32")

            # Fallback to Int32 if type is unknown or Any
            if julia_underlying == "Any" || julia_underlying == "unknown"
                julia_underlying = "Int32"
            end

            enumerators = get(enum_info, "enumerators", [])

            if _imported(enum_key)
                # The owner's module defines it; a field or Tier 2 argument of
                # this type still needs its width here.
                emitted_enum_base[enum_name] = julia_underlying
                haskey(_C_PRIM_FIELD_LAYOUT, julia_underlying) &&
                    (emitted_enum_layout[enum_name] = _C_PRIM_FIELD_LAYOUT[julia_underlying])
                continue
            end

            if !isempty(enumerators)
                # Sanitize first, then choose the shape. Mirrors GeneratorC.jl's
                # DWARF enum site exactly — a C++ `enum` used as a mask is the same
                # problem, and the two generators diverging on one decision is the
                # failure this codebase keeps re-learning. These are the BASE
                # names: `_render_enum_chunks` applies the collision prefix and
                # the keyword escape (`_enumerator_julia_name`).
                members = Pair{String,Any}[]
                seen_names = Set{String}()
                for enumerator in enumerators
                    name = _sanitize_enumerator(:cpp, get(enumerator, "name", "Unknown"))
                    name in seen_names && continue
                    push!(seen_names, name)
                    push!(members, name => _enumerator_value(get(enumerator, "value", 0), julia_underlying))
                end

                # Same member set already emitted under another name? Alias it
                # rather than re-binding every member. Sorting makes the
                # signature order-independent; `sort(collect(enum_types))` puts
                # `dnnl_data_type_t` ahead of `key_type` here, but relying on
                # alphabetical luck for which name wins is not a plan, so the
                # first emitted name is simply the canonical one.
                enum_sig = sort(members, by=first)
                if haskey(emitted_enum_sigs, enum_sig)
                    canonical = emitted_enum_sigs[enum_sig]
                    haskey(emitted_enum_layout, canonical) &&
                        (emitted_enum_layout[enum_name] = emitted_enum_layout[canonical])
                    haskey(emitted_enum_base, canonical) &&
                        (emitted_enum_base[enum_name] = emitted_enum_base[canonical])
                    if canonical != enum_name
                        push!(enum_chunks, _PendingEnumAlias(enum_name, canonical, """
                        # $enum_name is $canonical under a different DWARF spelling
                        # (a std::map member typedef carries its key/value enum's
                        # enumerators). Aliased rather than re-emitted: a second
                        # `@enum` would rebind every member name to this type and
                        # break ccalls expecting $canonical.
                        const $enum_name = $canonical

                        """))
                    end
                    continue
                end
                emitted_enum_sigs[enum_sig] = enum_name
                emitted_enum_base[enum_name] = julia_underlying
                # `@enum X::T` and the bitflag alias `const X = T` both have T's layout.
                haskey(_C_PRIM_FIELD_LAYOUT, julia_underlying) &&
                    (emitted_enum_layout[enum_name] = _C_PRIM_FIELD_LAYOUT[julia_underlying])

                push!(enum_chunks, _PendingEnum(enum_name,
                    "C++ enum: $enum_name (underlying type: $underlying_type)",
                    julia_underlying, members))
            else
                # Defined with no enumerators (`enum class byte : unsigned char
                # {};`, `std::byte`): an integer type of its own. Never an
                # alias of another empty enum, which the member-set dedup
                # above would make it.
                emitted_enum_base[enum_name] = julia_underlying
                haskey(_C_PRIM_FIELD_LAYOUT, julia_underlying) &&
                    (emitted_enum_layout[enum_name] = _C_PRIM_FIELD_LAYOUT[julia_underlying])
                push!(enum_chunks, _PendingEnum(enum_name,
                    "C++ enum: $enum_name (underlying type: $underlying_type, no enumerators)",
                    julia_underlying, Pair{String,Any}[]))
            end
        end

        push!(enum_chunks, "\n")
    end

    # =============================================================================
    # ENUM GENERATION (from Headers - supplementary)
    # =============================================================================
    # Add enums found in headers that weren't in DWARF (unused/optimized away)
    header_enums = get(metadata, "header_enums", Dict())
    if !isempty(header_enums)
        added_header_enums = 0
        # Sorted: emission order must not follow the Dict's (see the DWARF enums).
        for enum_name in sort!(collect(keys(header_enums)); by = string)
            members = header_enums[enum_name]
            # Skip if already defined from DWARF (match on the raw name)
            if enum_name in enum_names
                continue
            end
            # Sanitized form used for emission so it can't shadow a Base binding.
            enum_name_jl = _sanitize_cpp_type_name(string(enum_name))

            if !isempty(members)
                if added_header_enums == 0
                    push!(enum_chunks, """
                    # =============================================================================
                    # Enum Definitions (from Headers - supplementary)
                    # =============================================================================
                    # These enums were not in DWARF (unused code eliminated by compiler)

                    """)
                end

                # Choose underlying type based on value range
                min_val = minimum(v for (_, v) in members)
                max_val = maximum(v for (_, v) in members)
                underlying = if min_val >= 0 && max_val > typemax(Int32)
                    "UInt32"
                elseif min_val < typemin(Int32) || max_val > typemax(Int32)
                    "Int64"
                else
                    "Cint"
                end

                # Sanitize first, then choose the shape — see the DWARF enum site
                # above. `emitted`, not `members`: the loop variable is taken.
                # Base names; the renderer prefixes and escapes.
                emitted = Pair{String,Any}[]
                seen_names = Set{String}()
                for (member_name, value) in members
                    n = _sanitize_enumerator(:cpp, member_name)
                    n in seen_names && continue
                    push!(seen_names, n)
                    push!(emitted, n => value)
                end

                push!(enum_chunks, _PendingEnum(enum_name_jl,
                    "C++ enum: $enum_name (from header - not in DWARF)",
                    underlying, emitted))
                added_header_enums += 1
            end
        end

        if added_header_enums > 0
            push!(enum_chunks, "\n")
        end
    end

    # =============================================================================
    # STRUCT GENERATION (from DWARF)
    # =============================================================================

    # Create a mapping from sanitized Julia name back to raw C++ name for resolving dependencies
    julia_to_cpp_struct = Dict{String, String}()
    # Sorted, so of two names that sanitize alike the same one is kept every time.
    for struct_name in sort!(collect(struct_types))
        julia_to_cpp_struct[_sanitize_cpp_type_name(struct_name)] = struct_name
    end

    # Scan for ALL referenced struct types that need forward declarations.
    # This includes:
    # 1. Types referenced via Ptr{T} that have no DWARF definition (truly opaque)
    # 2. Types referenced via Ptr{T} that DO have definitions but may appear later
    #    in topological order (forward reference problem)
    # We use `mutable struct Foo end` for truly opaque types, and for defined types
    # we don't forward-declare (they'll be defined in topo order).
    opaque_structs = Set{String}()
    ptr_referenced_structs = Set{String}()  # Struct types referenced via Ptr{X}

    for (name, info) in dwarf_structs
        if !startswith(name, "__enum__") && haskey(info, "members")
            members = get(info, "members", [])
            for member in members
                julia_type = get(member, "julia_type", "Any")
                # Extract inner type from Ptr{T} (recursively for Ptr{Ptr{T}})
                inner = julia_type
                found_ptr = false
                while startswith(inner, "Ptr{") && endswith(inner, "}")
                    inner = inner[5:end-1]
                    found_ptr = true
                end

                # Scan for ALL struct type references in this julia_type
                # Handles: Ptr{Foo}, NTuple{N, Ptr{Foo}}, Ptr{Ptr{Foo}}, Ref{Foo}, etc.
                builtin_types = Set(["Cvoid", "Cint", "Cuint", "Cintptr_t", "Cuintptr_t", "Clong", "Culong", "Cshort", "Cushort",
                                     "Cchar", "Cuchar", "Cfloat", "Cdouble", "Bool", "UInt8", "Int8",
                                     "UInt16", "Int16", "UInt32", "Int32", "UInt64", "Int64", "Csize_t",
                                     "Clonglong", "Culonglong", "Cptrdiff_t", "Cssize_t", "Cwchar_t",
                                     "Cstring", "Float32", "Float64", "ComplexF32", "ComplexF64",
                                     "Int128", "UInt128", "Any", "Nothing"])

                # Extract the base type by stripping known container prefixes
                base_ref = julia_type
                while true
                    if startswith(base_ref, "Ptr{") && endswith(base_ref, "}")
                        base_ref = base_ref[5:end-1]
                    elseif startswith(base_ref, "Ref{") && endswith(base_ref, "}")
                        base_ref = base_ref[5:end-1]
                    elseif startswith(base_ref, "NTuple{")
                        inner = peel_container_arg(base_ref)
                        if inner === nothing
                            break
                        end
                        base_ref = inner
                    else
                        break
                    end
                end
                
                base_ref = strip(base_ref)
                
                # If the inner type is not a builtin, register it
                if !(base_ref in builtin_types) && !isempty(base_ref)
                    # We compare the raw string with struct_types
                    if base_ref in struct_types
                        push!(ptr_referenced_structs, base_ref)
                    else
                        push!(opaque_structs, base_ref)
                    end
                end
            end
        end
    end

    # Also scan function parameter and return types for struct references.
    # Types like sqlite3_blob only appear in function signatures, not struct members.
    _builtin_types = Set(["Cvoid", "Cint", "Cuint", "Cintptr_t", "Cuintptr_t", "Clong", "Culong", "Cshort", "Cushort",
                          "Cchar", "Cuchar", "Cfloat", "Cdouble", "Bool", "UInt8", "Int8",
                          "UInt16", "Int16", "UInt32", "Int32", "UInt64", "Int64", "Csize_t",
                          "Clonglong", "Culonglong", "Cptrdiff_t", "Cssize_t", "Cwchar_t",
                          "Cstring", "Float32", "Float64", "ComplexF32", "ComplexF64",
                                     "Int128", "UInt128", "Any", "Nothing"])
    for func in functions
        all_types = String[]
        for param in get(func, "parameters", [])
            push!(all_types, get(param, "julia_type", "Any"))
        end
        ret = get(func, "return_type", nothing)
        if !isnothing(ret)
            push!(all_types, get(ret, "julia_type", "Cvoid"))
        end
        for julia_type in all_types
            base_ref = julia_type
            while true
                if startswith(base_ref, "Ptr{") && endswith(base_ref, "}")
                    base_ref = base_ref[5:end-1]
                elseif startswith(base_ref, "Ref{") && endswith(base_ref, "}")
                    base_ref = base_ref[5:end-1]
                elseif startswith(base_ref, "NTuple{")
                    inner = peel_container_arg(base_ref)
                    if inner === nothing
                        break
                    end
                    base_ref = inner
                else
                    break
                end
            end
            base_ref = strip(base_ref)
            if !(base_ref in _builtin_types) && !isempty(base_ref)
                if base_ref in struct_types
                    push!(ptr_referenced_structs, base_ref)
                else
                    push!(opaque_structs, base_ref)
                end
            end
        end
    end

    struct_chunks = String[]
    # Records C aligns to 16 bytes or more, by Julia name (`_record_storage_align`),
    # declared after the structs (`_over_aligned_chunk`).
    over_aligned = Dict{String,Int}()
    # The structs with a `std::string` member Julia reads in place, each with
    # those fields (`_text_members_chunk`): for the wrap's report.
    text_member_structs = Dict{String,Vector{String}}()
    # ...and the members of every type emitted here, by its Julia name
    # (`_member_record`), for `_members_section`.
    member_records = Dict{String,Any}()
    union_accessor_chunks = String[]  # Deferred union accessors (emitted after all struct defs)
    # ...and those of the kinds of member that had none up to 5.1.0
    # (`_drop_shadowed_union_accessors!`).
    added_union_accessors = String[]
    # Per record that can be an anonymous member, by its Julia name: how the
    # record around it reads and writes each name it exposes, as expressions of
    # its value (`_union_reach`, `_record_reach`).
    member_reach = Dict{String,Any}()
    # The `get_`/`set_!` functions of a bitfield record's plain members, which
    # give way to a library function of the same signature.
    bits_member_chunks = Set{String}()
    struct_member_fields = Dict{String,Set{String}}()  # the fields of a struct that are not padding
    blob_setters_emitted = false  # gates the one module-level `setproperties`
    # Per byte blob, each member's C name => the name its accessors answer
    # (`_blob_member_name`): the layout table keys the member by it
    # (`_layout_chunk`'s `member_keys`). Also per struct of fields with two
    # members of one field name, each member's field (`_twin_member_fields`).
    blob_member_keys = Dict{String,Dict{String,String}}()
    field_setters_emitted = false  # gates the helper the field-struct setters call
    # Seeded inside the struct-emission block. Must exist even when DWARF
    # reports zero types (hello_world): function signatures still gate
    # parameter annotations on this set.
    defined_struct_names = Set{String}()
    # The structs declared with no field and never given one: a class only
    # declared, a smart pointer, a `std::function`. No value of one exists
    # (`_value_ref_bytes`).
    placeholder_struct_names = Set{String}()
    placeholder_cxx_names = Dict{String,String}()          # ...and the C++ name each stands for

    # Emit forward declarations for:
    # 1. Truly opaque types (no DWARF definition) — as mutable struct
    # 2. Struct types referenced via Ptr{X} — as empty struct (will be redefined with fields later)
    # This ensures Ptr{X} fields can reference types defined later in the file.
    # BUT: skip forward declarations for types that will get a real DWARF definition,
    # since Julia doesn't allow redefining a struct with the same name.
    all_forward_decls = union(opaque_structs, ptr_referenced_structs)
    placeholder_sizes = _placeholder_sizes(metadata, _sanitize_cpp_type_name)

    # Build set of sanitized names that will get real DWARF definitions
    dwarf_defined_names = Set{String}()
    for (name, info) in dwarf_structs
        _stl_internal(name) && continue
        s = _sanitize_cpp_type_name(name)
        s = replace(s, "*" => "Ptr")
        s = replace(s, "&" => "Ref")
        s = replace(s, r"[^a-zA-Z0-9_]" => "_")
        push!(dwarf_defined_names, s)
    end
    # Also exclude enum names — they're already defined via @enum, under the
    # name `_sanitize_cpp_type_name` gives them. The raw name missed every enum
    # it changes (`Type` is emitted as `c_Type`): box2d got `struct c_Type end`
    # after `@enum c_Type`, and Julia 1.12 lets that replace the enum, so every
    # field and signature naming it below meant an empty struct.
    union!(dwarf_defined_names, enum_names)
    union!(dwarf_defined_names, (_sanitize_cpp_type_name(e) for e in enum_names))

    if !isempty(all_forward_decls)
        # The banner is taken back below when every candidate is filtered out.
        forward_banner_at = length(struct_chunks) + 1
        push!(struct_chunks, """
        # =============================================================================
        # Forward Declarations (Opaque + Ptr-referenced types)
        # =============================================================================

        """)
        seen_forward_decls = Set{String}()
        for name in sort(collect(all_forward_decls))
            # Skip STL internal types
            _stl_internal(name) && continue
            # Skip blocklisted internal/system types
            name in _INTERNAL_TYPE_BLOCKLIST && continue

            # Sanitize
            s_name = _sanitize_cpp_type_name(name)
            s_name = replace(s_name, "*" => "Ptr")
            s_name = replace(s_name, "&" => "Ref")
            s_name = replace(s_name, r"[^a-zA-Z0-9_]" => "_")

            # Skip names that are Julia keywords or builtins
            if s_name in ("char", "int", "void", "bool", "float", "double", "long", "short")
                continue
            end

            # Skip duplicates (different C++ names can sanitize to the same Julia identifier)
            s_name in seen_forward_decls && continue
            push!(seen_forward_decls, s_name)

            # Skip forward declaration if this type will get a real DWARF definition later
            s_name in dwarf_defined_names && continue

            push!(struct_chunks, _placeholder_chunk(s_name, placeholder_sizes))
            push!(placeholder_struct_names, s_name)
            placeholder_cxx_names[s_name] = String(name)
        end
        push!(struct_chunks, "\n")
        length(struct_chunks) == forward_banner_at + 1 &&
            deleteat!(struct_chunks, forward_banner_at:length(struct_chunks))
    end

    # A factory class's Julia type (the idiomatic section) is defined after
    # every record, but a record's field can name it: `struct Cage { Animal
    # *pet; }` gives `pet::Ptr{Animal}`, which Julia resolves when `Cage` is
    # defined. The types of the classes a field names go in this slot, ahead of
    # every record; their constructors stay in the idiomatic section
    # (`_idiomatic_early_type`). Filled there, from `idiomatic_named_early`,
    # which the field emitter fills with what it wrote. Empty otherwise, so a
    # wrapper no field of which names a factory class is unchanged.
    idiomatic_early_slot = 0
    idiomatic_named_early = Set{String}()

    if !isempty(struct_types)
        push!(struct_chunks, "")
        idiomatic_early_slot = length(struct_chunks)
        push!(struct_chunks, """
        # =============================================================================
        # Struct Definitions (from DWARF debug info)
        # =============================================================================

        """)

        # Topologically sort structs by dependencies
        # Build dependency graph: struct_name => [dependencies]
        struct_deps = Dict{String, Set{String}}()
        struct_soft_deps = Dict{String, Set{String}}()

        for struct_name in struct_types
            deps = Set{String}()
            soft_deps = Set{String}()

            if haskey(dwarf_structs, struct_name)
                struct_info = dwarf_structs[struct_name]
                members = get(struct_info, "members", [])

                for member in members
                    julia_type = get(member, "julia_type", "Any")

                    # Extract type name from various wrapper types:
                    #   Ptr{Foo} -> Foo (soft dep)
                    #   NTuple{N, Foo} -> Foo (hard dep, needs full definition first)
                    #   Ref{Foo} -> Foo (hard dep)
                    #   Foo -> Foo (hard dep, direct by-value embedding)
                    dep_type = nothing
                    is_soft = false

                    if startswith(julia_type, "Ptr{")
                        inner = peel_container_arg(julia_type)
                        if inner !== nothing
                            dep_type = unwrap_foreign_type(inner)
                            is_soft = true
                        end
                    elseif startswith(julia_type, "NTuple{")
                        inner = peel_container_arg(julia_type)
                        if inner !== nothing
                            # `NTuple{N, Ptr{Later}}` does not need Later's layout (a
                            # pointer is pointer-wide) but Julia still evaluates
                            # the name while defining the struct. Order Later
                            # first. A cycle is rewritten to `Ptr{Cvoid}` by
                            # `_resolve_forward_ptr`.
                            if startswith(inner, "Ptr{")
                                dep_type = unwrap_foreign_type(inner)
                            else
                                dep_type = unwrap_foreign_type(inner)
                            end
                        end
                    elseif startswith(julia_type, "Ref{")
                        inner = peel_container_arg(julia_type)
                        if inner !== nothing
                            dep_type = unwrap_foreign_type(inner)
                        end
                    else
                        dep_type = julia_type
                    end

                    if !isnothing(dep_type)
                        # Look up by raw name first, then by sanitized name
                        # (template types in Ref{...}/Ptr{...} use raw C++ names
                        #  but the dictionary is keyed by sanitized Julia names)
                        cpp_dep = if haskey(julia_to_cpp_struct, dep_type)
                            julia_to_cpp_struct[dep_type]
                        else
                            sanitized = _sanitize_cpp_type_name(dep_type)
                            haskey(julia_to_cpp_struct, sanitized) ? julia_to_cpp_struct[sanitized] : nothing
                        end
                        if !isnothing(cpp_dep) && cpp_dep != struct_name
                            if is_soft
                                push!(soft_deps, cpp_dep)
                            else
                                push!(deps, cpp_dep)
                            end
                        end
                    end
                end
                # A non-virtual base's members are this record's fields too
                # (`flatten_struct_members`), so the base is a hard dependency:
                # emitted first, its own dependencies before it. A record with
                # no member of its own had no dependency at all and sorted
                # first, so its inherited `btVector3` fields came out as bytes
                # and its `btConvexPolyhedron*` as `Ptr{Cvoid}` (2026-11-14).
                for base in get(struct_info, "base_classes", [])
                    base isa AbstractDict || continue
                    get(base, "virtual", false) == true && continue   # never flattened
                    bt = replace(String(get(base, "type", "")), r"^(class|struct)\s+" => "")
                    isempty(bt) && continue
                    _base_names_other_type(base, struct_name) && continue
                    cpp_dep = haskey(dwarf_structs, bt) ? bt :
                              get(julia_to_cpp_struct, _sanitize_cpp_type_name(bt), nothing)
                    (cpp_dep === nothing || cpp_dep == struct_name) || push!(deps, cpp_dep)
                end
            end

            struct_deps[struct_name] = deps
            struct_soft_deps[struct_name] = soft_deps
        end

        # Topological sort using Kahn's algorithm
        sorted_structs = String[]
        remaining_hard = Dict(k => copy(v) for (k, v) in struct_deps)
        remaining_soft = Dict(k => copy(v) for (k, v) in struct_soft_deps)

        while !isempty(remaining_hard)
            # Find structs with no hard AND no soft dependencies
            ready = [name for (name, deps) in remaining_hard if isempty(deps) && isempty(remaining_soft[name])]

            if isempty(ready)
                # Break soft dependency cycle: find structs with no hard dependencies
                ready = [name for (name, deps) in remaining_hard if isempty(deps)]
            end

            if isempty(ready)
                # Circular hard dependency - just take alphabetically first
                ready = [sort(collect(keys(remaining_hard)))[1]]
            end

            for name in sort(ready)
                push!(sorted_structs, name)
                delete!(remaining_hard, name)
                delete!(remaining_soft, name)

                # Remove this struct from all dependency lists
                for deps in values(remaining_hard)
                    delete!(deps, name)
                end
                for deps in values(remaining_soft)
                    delete!(deps, name)
                end
            end
        end

        # Helper to recursively flatten struct members from base classes.
        # `base_off` is the byte offset of the current subobject in the
        # OUTERMOST derived object: base members' DWARF offsets are relative
        # to their own class, so under multiple inheritance a secondary base's
        # members must be rebased by the base subobject offset (from
        # DW_AT_data_member_location on the inheritance edge) or they collide
        # with the primary base's layout. Single inheritance rebases by 0 —
        # byte-identical to the old behavior.
        function flatten_struct_members(s_name, visited=Set{String}(); base_off::Int=0)
            if s_name in visited
                return []
            end
            push!(visited, s_name)

            all_members = []
            seen_names = Set{String}()
            # Two bases may declare same-named members (or a derived member
            # may shadow a base's). Both exist in the layout, but a Julia
            # struct can't have duplicate field names — rename later
            # duplicates with the class they came from.
            function push_dedup!(m, origin_tag)
                nm = string(get(m, "name", "unknown"))
                if nm in seen_names
                    m = copy(m)
                    renamed = "$(origin_tag)_$(nm)"
                    while renamed in seen_names
                        renamed *= "_"
                    end
                    m["name"] = renamed
                    nm = renamed
                end
                push!(seen_names, nm)
                push!(all_members, m)
            end

            if haskey(dwarf_structs, s_name)
                info = dwarf_structs[s_name]

                # First, add members from base classes (layout order — the
                # extractor sorts bases by subobject offset)
                bases = get(info, "base_classes", [])
                for base in bases
                    base_type = get(base, "type", "")
                    # Strip "class " or "struct " prefix if present
                    base_type = replace(base_type, r"^(class|struct)\s+" => "")
                    isempty(base_type) && continue
                    # Named like a type of this module that is another type
                    # (`_base_struct_key`): its members are not the base's.
                    _base_names_other_type(base, s_name) && continue

                    # Virtual base: its offset is vtable-resident, not static —
                    # flattening it at a guessed offset would corrupt every
                    # access. By design its members are reached through the
                    # dynamic `<Derived>_as_<Base>` upcast helper instead.
                    if get(base, "virtual", false) == true
                        @debug "$(s_name): virtual base $(base_type) not flattened (offset is dynamic; use the $(s_name)_as_* upcast helper)"
                        continue
                    end

                    sub_off = get(base, "offset", 0)
                    sub_off = sub_off isa Integer ? Int(sub_off) : 0
                    base_tag = replace(base_type, r"[^A-Za-z0-9_]" => "_")
                    for m in flatten_struct_members(base_type, visited; base_off = base_off + sub_off)
                        push_dedup!(m, base_tag)
                    end
                end

                # Then add own members, rebased into the outermost object
                own_members = get(info, "members", [])
                own_tag = replace(s_name, r"[^A-Za-z0-9_]" => "_")
                for m in own_members
                    if base_off != 0
                        m = copy(m)
                        off_str = get(m, "offset", "0x0")
                        off_val = isnothing(off_str) ? 0 : parse(Int, off_str)
                        m["offset"] = "0x" * string(off_val + base_off, base=16)
                        # DWARF4+ bitfields carry an absolute bit offset from
                        # the struct start — rebase it too
                        if haskey(m, "data_bit_offset")
                            m["data_bit_offset"] = m["data_bit_offset"] + base_off * 8
                        end
                    end
                    push_dedup!(m, own_tag)
                end
            end
            return all_members
        end

        # Pre-merge DWARF keys that sanitize to the same Julia name.
        # Multiple C++ template nesting depths (e.g., "Matrix<double,-1,-1> >" vs
        # "Matrix<double,-1,-1> > >") sanitize to the same identifier.
        # Keep the one with the largest byte_size and most members.
        best_dwarf_key = Dict{String, String}()  # sanitized_name -> best struct_name
        for struct_name in sorted_structs
            struct_name in enum_names && continue
            _stl_internal(struct_name) && continue
            
            jname = _sanitize_cpp_type_name(struct_name)
            jname = replace(jname, "*" => "Ptr")
            jname = replace(jname, "&" => "Ref")
            jname = replace(jname, r"[^a-zA-Z0-9_]" => "_")
            
            if !haskey(best_dwarf_key, jname)
                best_dwarf_key[jname] = struct_name
            else
                old_key = best_dwarf_key[jname]
                if haskey(dwarf_structs, struct_name) && haskey(dwarf_structs, old_key)
                    old_info = dwarf_structs[old_key]
                    new_info = dwarf_structs[struct_name]
                    old_bs = try; s = get(old_info, "byte_size", "0"); startswith(string(s), "0x") ? parse(Int, string(s)[3:end], base=16) : parse(Int, string(s)); catch; 0; end
                    new_bs = try; s = get(new_info, "byte_size", "0"); startswith(string(s), "0x") ? parse(Int, string(s)[3:end], base=16) : parse(Int, string(s)); catch; 0; end
                    old_mc = length(get(old_info, "members", []))
                    new_mc = length(get(new_info, "members", []))
                    if new_bs > old_bs || (new_bs == old_bs && new_mc > old_mc)
                        best_dwarf_key[jname] = struct_name
                    end
                elseif haskey(dwarf_structs, struct_name) && !haskey(dwarf_structs, old_key)
                    best_dwarf_key[jname] = struct_name
                end
            end
        end

        seen_struct_defs = Set{String}()
        defined_struct_names = Set{String}()
        if @isdefined(seen_forward_decls)
            # Only seed with forward decls that were actually emitted (not DWARF-defined skips)
            for s in seen_forward_decls
                if !(s in dwarf_defined_names)
                    push!(defined_struct_names, s)
                end
            end
        end
        # A factory class is defined wherever a field names it (the slot above),
        # so a record sorted ahead of its DWARF entry (a pointer cycle broken in
        # the record's favour) keeps `Ptr{Class}` too, instead of `Ptr{Cvoid}`.
        union!(defined_struct_names, keys(idiomatic_classes))
        blob_struct_names = Set{String}()  # Track which structs became byte-blobs
        # Field-emitted structs with bytes over a float or double (see the
        # dispatch decision), and what `_type_has_sse` resolves names with.
        sse_bytes_struct_names = Set{String}()
        _record_key = function (name)
            haskey(dwarf_structs, name) && !startswith(name, "__enum__") && return name
            jn = replace(replace(replace(_sanitize_cpp_type_name(name), "*" => "Ptr"), "&" => "Ref"),
                         r"[^a-zA-Z0-9_]" => "_")
            k = get(best_dwarf_key, jn, nothing)
            return k !== nothing && haskey(dwarf_structs, k) ? k : nothing
        end
        _enum_jl_names = Set{String}(_sanitize_cpp_type_name(e) for e in enum_names)
        _is_enum_name = name -> name in enum_names || _sanitize_cpp_type_name(name) in _enum_jl_names
        # Julia (sizeof, alignment) of every type emitted so far, as a FIELD, for
        # `_prove_julia_layout`: proven-exact structs, blobs, anonymous unions and
        # enums. Named unions are `mutable` and embed as a pointer.
        # Enums as emitted: an alias has its canonical's layout, not its own
        # DWARF one.
        jl_layouts = Dict{String,Tuple{Int,Int}}(emitted_enum_layout)
        jl_mutable = Set{String}()
        # Every record emitted as a `mutable struct` of its C bytes (a named
        # union, a bitfield record), with its size. An accessor must build one
        # from bytes: `unsafe_load(Ptr{T})` reads C's bytes as an object
        # reference (abi_fuzz X5).
        jl_byte_records = Dict{String,Int}()
        # A library record is measured without the system records that are here
        # only because a function points at one (`_adopt_pointee_records!`), so
        # none changes its shape by them; those see every layout.
        library_records = _library_records(dwarf_structs)
        pointee_layouts = Dict{String,Tuple{Int,Int}}()
        for struct_name in sorted_structs
            # Skip if this is actually an enum (enums are generated separately)
            if struct_name in enum_names
                continue
            end

            # Skip STL internal implementation types (they leak from DWARF when
            # template instantiation is forced, but are not useful to Julia users)
            if _stl_internal(struct_name)
                continue
            end

            # Skip compiler/libc internal types
            if struct_name in _INTERNAL_TYPE_BLOCKLIST
                continue
            end

            # Sanitize struct name for Julia (replace < > , with _)
            julia_struct_name = _sanitize_cpp_type_name(struct_name)
            julia_struct_name = replace(julia_struct_name, "*" => "Ptr")
            julia_struct_name = replace(julia_struct_name, "&" => "Ref")
            julia_struct_name = replace(julia_struct_name, r"[^a-zA-Z0-9_]" => "_")

            # Skip duplicate sanitized names — only process the "best" DWARF key
            # (the one with largest byte_size / most members)
            if julia_struct_name in seen_struct_defs
                continue
            end
            if haskey(best_dwarf_key, julia_struct_name) && best_dwarf_key[julia_struct_name] != struct_name
                continue
            end
            push!(seen_struct_defs, julia_struct_name)
            push!(defined_struct_names, julia_struct_name)
            pointee = _is_pointee(get(dwarf_structs, struct_name, nothing))
            layout_records = pointee ? dwarf_structs : library_records
            field_layouts = pointee ? merge!(pointee_layouts, jl_layouts) : jl_layouts

            # Imported: one `const` naming the owner's type is its whole definition
            # here. What a FIELD of this type measures as comes from the owner's
            # manifest, so a record embedding it still proves its layout, and a
            # blob stays a blob for the dispatch decision.
            if _imported(struct_name)
                imp = _import_of(dwarf_structs[struct_name])
                lay = get(imp, "layout", nothing)
                kind = String(get(imp, "kind", "struct"))
                if kind in ("mutable", "idiomatic")
                    push!(jl_mutable, julia_struct_name)
                    kind == "mutable" && (jl_byte_records[julia_struct_name] = _parse_dwarf_size(dwarf_structs[struct_name]))
                elseif lay isa AbstractVector && length(lay) == 2
                    field_layouts[julia_struct_name] = (Int(lay[1]), Int(lay[2]))
                end
                kind == "blob" && push!(blob_struct_names, julia_struct_name)
                get(imp, "class_risk", false) == true && push!(sse_bytes_struct_names, julia_struct_name)
                continue
            end

            # Skip DWARF struct generation if we are generating a high-level idiomatic wrapper
            if haskey(idiomatic_classes, julia_struct_name)
                let ms = [m for m in flatten_struct_members(struct_name) if get(m, "offset", nothing) !== nothing]
                    member_records[julia_struct_name] =
                        _member_record(:factory, ms, _blob_member_names(ms, make_cpp_identifier))
                end
                continue
            end

            # A record C aligns to 16 bytes or more may be placed where C would
            # not put it; it is declared to `RepliBuild.AlignedRecords` after the
            # structs where Julia's placement falls short (`_over_aligned_chunk`
            # reads the final text and decides).
            let a = _record_storage_align(get(dwarf_structs, struct_name, nothing), layout_records;
                                          best_dwarf_key)
                a > 0 && (over_aligned[julia_struct_name] = a)
            end

            # Check if we have DWARF member information for this struct
            if haskey(dwarf_structs, struct_name)
                struct_info = dwarf_structs[struct_name]
                kind = get(struct_info, "kind", "struct")
                
                # SPECIAL HANDLING FOR UNIONS
                #
                # A `mutable struct` is a reference when it is a field, so a
                # union member embedded that way is a pointer: `{union; double}`
                # becomes 24 bytes instead of 16 and the double is read back as
                # 0. Anonymous unions exist only to be embedded. Emit them as an
                # immutable byte region of the DWARF size, which Julia inlines.
                # Named unions stay mutable: they are passed by value, and the
                # accessors need `pointer_from_objref`.
                if kind == "union"
                    byte_size_str = get(struct_info, "byte_size", "0x0")
                    byte_size = parse(Int, byte_size_str)
                    members = get(struct_info, "members", [])

                    if byte_size == 0
                        # Fallback if size missing
                        for m in members
                            m_size = get(m, "size", 0)
                            byte_size = max(byte_size, m_size)
                        end
                        if byte_size == 0; byte_size = 8; end # Panic fallback
                    end

                    # Anonymous → immutable, so a parent struct inlines the bytes.
                    # Named → mutable, so `pointer_from_objref` on a by-value
                    # union still works.
                    # So is a system union that is here because a function points
                    # at one (`pthread_mutex_t`): an array of a mutable type
                    # holds references where C has the unions.
                    anon_union = get(struct_info, "anonymous", false) == true || pointee
                    union_head = anon_union ? "struct" : "mutable struct"
                    # As a FIELD: the anonymous one is its bytes, the named one a reference.
                    anon_union ? (field_layouts[julia_struct_name] = (byte_size, 1)) :
                                 push!(jl_mutable, julia_struct_name)
                    anon_union || (jl_byte_records[julia_struct_name] = byte_size)

                    push!(struct_chunks, """
                    # C union: $struct_name (size $byte_size bytes)
                    $union_head $julia_struct_name
                        data::NTuple{$byte_size, UInt8}
                    end
                    $julia_struct_name() = $julia_struct_name(ntuple(i -> 0x00, $byte_size))

                    """)

                    # Every struct name PRESENT IN DWARF — this is the generator's
                    # intent, not its output. The two disagree constantly: names are
                    # dropped above as STL-internal (~894), blocklisted (~899), or
                    # as duplicate sanitized spellings (~911/914), and none of those
                    # are ever emitted.
                    #
                    # Screening the union accessors below against THIS set is what
                    # let llama.cpp emit `get__M_pos(...)::_normal_iterator_...` for
                    # an STL iterator that no chunk declares — an eager annotation,
                    # so the module died at load. Use `defined_struct_names` (filled
                    # as structs are actually emitted) for the emit/skip decision;
                    # this set is kept only for the reference lookups.
                    # Same lesson as the 2026-08-02 ccall fix: gate on what was
                    # emitted, never on what was intended.
                    known_struct_names = Set{String}()
                    for sn in keys(dwarf_structs)
                        push!(known_struct_names, _sanitize_cpp_type_name(sn))
                    end

                    # Julia primitive types that are always available
                    julia_builtins = Set(["Cvoid", "Cint", "Cuint", "Cchar", "Cuchar",
                        "Cshort", "Cushort", "Clong", "Culong", "Clonglong", "Culonglong",
                        "Cfloat", "Cdouble", "Cstring", "Csize_t", "Cssize_t", "Cptrdiff_t",
                        "Bool", "Int8", "UInt8", "Int16", "UInt16", "Int32", "UInt32",
                        "Int64", "UInt64", "Float32", "Float64", "Nothing"])

                    # What a member that is no array is read as (`_union_member_type`).
                    _leaf = function (t, in_array)
                        startswith(t, "Vector{") && return nothing
                        # An enum, under the name the module emits it with.
                        if _is_enum_name(t)
                            en = _sanitize_cpp_type_name(t)
                            haskey(emitted_enum_layout, en) && return (en, 0)
                        end
                        # A pointer, typed as a byte blob's is once every type
                        # is written (`_type_blob_pointers!`). Read before the
                        # sanitizer, which folds `Ptr{Cint}` into a name nothing
                        # binds.
                        pm = match(r"^((?:Ptr\{)+)([^{}]+)(\}+)$", t)
                        if pm !== nothing
                            to = String(pm.captures[2])
                            _stl_internal(to) && return ("Ptr{Cvoid}", 0)
                            to in emitted_record_names && (to = _sanitize_cpp_type_name(to))
                            return (_blob_pointer_mark(pm.captures[1] * to * pm.captures[3]), 0)
                        end
                        # Sanitize member type name to match struct definitions
                        t = _sanitize_cpp_type_name(t)
                        (t in julia_builtins || haskey(_C_PRIM_FIELD_LAYOUT, t)) && return (t, 0)
                        # Non-pointer, non-primitive, non-emitted struct — skip.
                        # `defined_struct_names`, not `known_struct_names`: the
                        # accessors' annotations are eager, so a name that DWARF
                        # mentions but no chunk declares takes the whole module
                        # down at load, not just this accessor.
                        t in defined_struct_names || return nothing
                        # (An owning factory type is no element: it holds a pointer.)
                        in_array && haskey(idiomatic_classes, t) && return nothing
                        # A named union or a bitfield record is a `mutable
                        # struct`: built from its bytes (abi_fuzz X5).
                        return (t, get(jl_byte_records, t, 0))
                    end

                    # Generate typed accessor functions for each union member
                    read_members = String[]
                    reached = Tuple{Any,String,Bool}[]      # (member, type, settable)
                    for m in members
                        m_name = get(m, "name", "")
                        m_julia_type = get(m, "julia_type", "Any")
                        if isempty(m_name) || m_julia_type == "Any"
                            continue
                        end
                        member_type = _union_member_type(m_julia_type, _leaf)
                        member_type === nothing && continue
                        added = _array_type_parts(m_julia_type) !== nothing || startswith(m_julia_type, "Ptr{") ||
                                haskey(emitted_enum_layout, member_type[1])
                        added && !_new_union_accessor(m) && continue
                        settable = !added || get(m, "nontrivial", false) != true

                        # Sanitize member name for Julia identifier
                        safe_m_name = replace(m_name, r"[^A-Za-z0-9_]" => "_")
                        # Immutable unions have no object identity to store through:
                        # their accessors read and write a `Ref` of the byte tuple.
                        (getter, setter) = _union_accessors(julia_struct_name, safe_m_name, m_name, member_type[1];
                                                            elem_bytes = member_type[2], held_by_value = anon_union)
                        push!(union_accessor_chunks, getter)
                        settable && push!(union_accessor_chunks, setter)
                        # Nothing in the library takes an unnamed union by its name.
                        added && !anon_union && push!(added_union_accessors, getter, setter)
                        push!(read_members, "s === :$m_name")
                        push!(reached, (m, member_type[1], settable))
                        push!(exports, "get_$(safe_m_name)")
                        settable && push!(exports, "set_$(safe_m_name)!")
                    end
                    _note_members_left_out!(struct_chunks, length(struct_chunks), members, read_members)

                    # An anonymous union answers its members' names, as a byte
                    # blob does, and hands them to the record around it. `data`
                    # stays its bytes.
                    if get(struct_info, "anonymous", false) == true
                        reach = _union_reach(reached, member_reach, m -> _member_definition_cpp(m, dwarf_structs, best_dwarf_key),
                                             make_cpp_identifier)
                        member_reach[julia_struct_name] = reach
                        append!(union_accessor_chunks, _union_property_chunks(julia_struct_name, reach, make_cpp_identifier))
                        blob_setters_emitted |= !isempty(reach)
                    end

                    continue
                end

                # BUG FIX: Recursively get all members including base classes
                members = flatten_struct_members(struct_name)

                if !isempty(members)
                    # Sort members by offset to ensure correct order
                    sort!(members, by = m -> begin
                        off = get(m, "offset", "0x0")
                        isnothing(off) ? 0 : parse(Int, off)
                    end)

                    # Check if this struct has bitfield members
                    has_bitfields = any(m -> haskey(m, "bit_size"), members)

                    if has_bitfields
                        byte_size_str = get(struct_info, "byte_size", "0x0")
                        byte_size = parse(Int, byte_size_str)
                        if byte_size == 0; byte_size = 8; end

                        push!(struct_chunks, """
                        # C struct with bitfields: $struct_name (size $byte_size bytes)
                        mutable struct $julia_struct_name
                            _data::NTuple{$byte_size, UInt8}
                        end
                        $julia_struct_name() = $julia_struct_name(ntuple(i -> 0x00, $byte_size))

                        """)
                        jl_byte_records[julia_struct_name] = byte_size
                        member_records[julia_struct_name] =
                            _member_record(:bits, members, _blob_member_names(members, make_cpp_identifier))

                        # Generate accessor functions for each member
                        for member in members
                            member_name = get(member, "name", "unknown")
                            julia_type = get(member, "julia_type", "Any")
                            safe_member = replace(member_name, r"[^A-Za-z0-9_]" => "_")

                            # Sanitize julia_type to avoid < > in function signatures
                            sanitized_type = julia_type
                            if occursin(r"[<>]", julia_type)
                                if occursin(r"Ptr\{[^}]+\}", julia_type)
                                    type_match = match(r"Ptr\{([^}]+)\}", julia_type)
                                    if !isnothing(type_match)
                                        inner_type = String(type_match.captures[1])
                                        if _stl_internal(inner_type)
                                            sanitized_type = "Ptr{Cvoid}"
                                        else
                                            sanitized_type = "Ptr{$(_sanitize_cpp_type_name(inner_type))}"
                                        end
                                    end
                                else
                                    if _stl_internal(julia_type)
                                        m_size = get(member, "size", 0)
                                        sanitized_type = m_size > 0 ? "NTuple{$m_size, UInt8}" : "Ptr{Cvoid}"
                                    else
                                        sanitized_type = _sanitize_cpp_type_name(julia_type)
                                    end
                                end
                            end
                            # A record or an enum, under the name it is declared
                            # with (`c_Ref`, `c_quote`, `c__`): spelled raw, the
                            # getter named Base's `Ref`, or did not parse.
                            julia_type = let m = match(r"^((?:Ptr\{|Ref\{)*)([^{}]+)(\}*)$", sanitized_type)
                                inner = m === nothing ? "" : String(m.captures[2])
                                (m !== nothing && (haskey(dwarf_structs, inner) || haskey(dwarf_structs, "__enum__" * inner))) ?
                                    m.captures[1] * _sanitize_cpp_type_name(inner) * m.captures[3] : sanitized_type
                            end

                            if haskey(member, "bit_size")
                                bit_size = member["bit_size"]

                                # Determine absolute bit offset
                                bit_offset = if haskey(member, "data_bit_offset")
                                    member["data_bit_offset"]
                                elseif haskey(member, "bit_offset_legacy")
                                    byte_off = parse(Int, get(member, "offset", "0x0"))
                                    byte_off * 8 + member["bit_offset_legacy"]
                                else
                                    0
                                end

                                byte_pos = bit_offset >> 3
                                bit_within_byte = bit_offset & 7
                                mask = (1 << bit_size) - 1
                                # A signed field reads sign-extended as its declared
                                # type and its setter takes that type's range
                                # (`_bitfield_signed_type`); a `bool`'s setter stores
                                # `true` for any integer but zero, as C does.
                                signed_t = _bitfield_signed_type(member, dwarf_structs)
                                store_prelude = _bitfield_store_prelude("set_$(safe_member)!", member, dwarf_structs)

                                # Getter with bit extraction
                                if bit_size <= 8 && bit_within_byte + bit_size <= 8
                                    # Single byte access
                                    getter_raw = "(s._data[$(byte_pos + 1)] >> $bit_within_byte) & $(mask)"
                                    push!(struct_chunks, """
                                    \"\"\"Get bitfield `$(_doc_member_name(member_name))` ($bit_size bits) from `$julia_struct_name`.\"\"\"
                                    function get_$(safe_member)(s::$julia_struct_name)::$(something(signed_t, "UInt32"))
                                        return $(signed_t === nothing ? "UInt32($getter_raw)" :
                                                 _bitfield_sign_extend(getter_raw, bit_size, signed_t))
                                    end

                                    \"\"\"Set bitfield `$(_doc_member_name(member_name))` ($bit_size bits) in `$julia_struct_name`.\"\"\"
                                    function set_$(safe_member)!(s::$julia_struct_name, v::Integer)
                                    $(store_prelude)    data = collect(s._data)
                                        cleared = data[$(byte_pos + 1)] & ~UInt8($(mask) << $bit_within_byte)
                                        data[$(byte_pos + 1)] = cleared | UInt8((UInt32(v) & $(mask)) << $bit_within_byte)
                                        s._data = NTuple{$byte_size, UInt8}(data)
                                    end

                                    """)
                                else
                                    # Multi-byte bitfield. The bytes it spans are assembled
                                    # into an integer wide enough for them. A fixed UInt32
                                    # load threw on every field wider than 32 bits (its mask
                                    # does not fit) and could read past the struct; it had no
                                    # setter either (abi_fuzz X6).
                                    span = bit_within_byte + bit_size
                                    nbytes = cld(span, 8)
                                    raw_t = span <= 16 ? "UInt16" : span <= 32 ? "UInt32" :
                                            span <= 64 ? "UInt64" : "UInt128"
                                    ret_t = bit_size <= 32 ? "UInt32" : "UInt64"
                                    mask_lit = "$raw_t(0x" * string((UInt128(1) << bit_size) - 1, base = 16) * ")"
                                    gather(src) = join(["($raw_t($src[$(byte_pos + 1 + k)]) << $(8k))"
                                                        for k in 0:nbytes-1], " | ")
                                    scatter = join(["    data[$(byte_pos + 1 + k)] = (raw >> $(8k)) % UInt8"
                                                    for k in 0:nbytes-1], "\n")
                                    push!(struct_chunks, """
                                    \"\"\"Get bitfield `$(_doc_member_name(member_name))` ($bit_size bits) from `$julia_struct_name`.\"\"\"
                                    function get_$(safe_member)(s::$julia_struct_name)::$(something(signed_t, ret_t))
                                        raw = $(gather("s._data"))
                                        return $(signed_t === nothing ? "$ret_t((raw >> $bit_within_byte) & $mask_lit)" :
                                                 _bitfield_sign_extend("(raw >> $bit_within_byte) & $mask_lit", bit_size, signed_t))
                                    end

                                    \"\"\"Set bitfield `$(_doc_member_name(member_name))` ($bit_size bits) in `$julia_struct_name`.\"\"\"
                                    function set_$(safe_member)!(s::$julia_struct_name, v::Integer)
                                    $(store_prelude)    data = collect(s._data)
                                        raw = $(gather("data"))
                                        m = $mask_lit << $bit_within_byte
                                        raw = (raw & ~m) | (((v % $raw_t) & $mask_lit) << $bit_within_byte)
                                    $scatter
                                        s._data = NTuple{$byte_size, UInt8}(data)
                                    end

                                    """)
                                end
                                push!(exports, "get_$(safe_member)")
                                push!(exports, "set_$(safe_member)!")
                            else
                                # Non-bitfield member in a bitfield struct — byte-offset accessor
                                # A static data member has no offset: it is no
                                # part of the object (its accessor is a global's).
                                get(member, "offset", nothing) === nothing && continue
                                byte_off = parse(Int, member["offset"])
                                # The write matching the getter, as a byte blob's
                                # is (`_blob_store_expr`). None for a member C++
                                # does not copy as its bytes, nor for a reference.
                                store = ""
                                settable = get(member, "nontrivial", false) != true &&
                                           get(member, "readonly", nothing) != "reference"
                                array_t = _byte_array_member_type(String(get(member, "julia_type", "Any")))
                                if haskey(jl_byte_records, julia_type)
                                    # A named union or bitfield record is a `mutable struct`:
                                    # build it from its bytes (abi_fuzz X5).
                                    nb = jl_byte_records[julia_type]
                                    if byte_off + nb <= byte_size
                                        push!(struct_chunks, """
                                        \"\"\"Get non-bitfield member `$(_doc_member_name(member_name))` from `$julia_struct_name`.\"\"\"
                                        function get_$(safe_member)(s::$julia_struct_name)::$julia_type
                                            return $julia_type(ntuple(i -> s._data[$byte_off + i], $nb))
                                        end

                                        """)
                                        push!(bits_member_chunks, struct_chunks[end])
                                        store = _blob_store_expr(member_name, byte_off, :mutable_record;
                                                                 struct_name = julia_type, nested_size = nb)
                                        push!(exports, "get_$(safe_member)")
                                    end
                                elseif array_t !== nothing || (julia_type != "Any" && !startswith(julia_type, "NTuple{"))
                                    array_t === nothing || (julia_type = array_t)
                                    # The bytes are read through a `Ref` the
                                    # getter holds and preserves, like a byte
                                    # blob's (below). It read
                                    # `pointer(collect(s._data))`: the array
                                    # the pointer points into was held by
                                    # nothing once `pointer` returned, so the
                                    # load read memory the collector was free
                                    # to take (2026-11-29; no wrong read was
                                    # seen, and none has to be for this to be
                                    # wrong).
                                    push!(struct_chunks, """
                                    \"\"\"Get non-bitfield member `$(_doc_member_name(member_name))` from `$julia_struct_name`.\"\"\"
                                    function get_$(safe_member)(s::$julia_struct_name)::$julia_type
                                        buf = Ref(getfield(s, :_data))
                                        return GC.@preserve buf unsafe_load(Ptr{$julia_type}(pointer_from_objref(buf) + $byte_off))
                                    end

                                    """)
                                    push!(bits_member_chunks, struct_chunks[end])
                                    push!(exports, "get_$(safe_member)")
                                    store = startswith(julia_type, "Ptr{") ?
                                        _blob_store_expr(member_name, byte_off, :pointer) :
                                        _blob_store_expr(member_name, byte_off, :primitive; julia_type)
                                end
                                if settable && !isempty(store)
                                    push!(struct_chunks, _bits_member_store_chunk(julia_struct_name, member_name, store))
                                    push!(bits_member_chunks, struct_chunks[end])
                                    push!(exports, "set_$(safe_member)!")
                                end
                            end
                        end

                        continue
                    end

                    # The members that are part of the object. A static data
                    # member, and clang's `__clang_vtable`, has no offset; sorted
                    # as offset 0 above, it would be a field at the front.
                    layout_members = filter(m -> get(m, "offset", nothing) !== nothing, members)

                    # Check if any member has unresolvable size (template types with no DWARF size info).
                    # When DWARF byte_size is known but member sizes aren't, use a byte blob to ensure
                    # the Julia struct has the correct total size for ABI safety.
                    _known_c_primitives = Set([
                        "int", "unsigned int", "int32_t", "uint32_t",
                        "long", "unsigned long", "long long", "unsigned long long", "int64_t", "uint64_t",
                        "short", "unsigned short", "int16_t", "uint16_t",
                        "char", "unsigned char", "signed char", "int8_t", "uint8_t",
                        "float", "double", "long double", "bool", "_Bool",
                        "size_t", "ssize_t", "ptrdiff_t", "intptr_t", "uintptr_t",
                        "wchar_t",
                    ])
                    has_unresolvable = false
                    for m in layout_members
                        if get(m, "size", 0) == 0
                            c_type_raw = strip(replace(get(m, "c_type", ""), r"\bconst\b" => ""))
                            c_type_raw = strip(c_type_raw)
                            if endswith(c_type_raw, "*") || endswith(c_type_raw, "&")
                                continue
                            end
                            if c_type_raw in _known_c_primitives
                                continue
                            end
                            has_unresolvable = true
                            break
                        end
                    end

                    byte_size_str = get(struct_info, "byte_size", "0x0")
                    byte_size = isnothing(byte_size_str) ? 0 :
                        (startswith(string(byte_size_str), "0x") ?
                         parse(Int, string(byte_size_str)[3:end], base=16) :
                         parse(Int, string(byte_size_str)))

                    # A member whose type is a record or enum of the library
                    # is spelled by the record's C name (`julia_type:
                    # "NTuple"`), and the module emits a record the sanitizer
                    # renames under another (`c_NTuple`, `c__` for an `enum
                    # _`). The field takes the emitted name, found by the
                    # key, as a signature takes it (`_record_name_as_emitted`):
                    # read as a Julia spelling, a library `struct NTuple` or
                    # `enum NTuple` was a field of Base's `NTuple`, another
                    # size, and a struct the layout tables contradicted
                    # (abi_fuzz identifier seeds 90 and 106, 2026-11-29); one
                    # of a `union x_` or `std::__cow_string` was its bytes.
                    # `nothing` when the spelling names no such record (the
                    # paths below read it), `:bytes` when the record cannot be
                    # a field here. Never re-sanitized: `c__` reads as `c_`.
                    _library_field_type = function (t::String)
                        # A name the build gave its scope (`ns::Outer::Inner`,
                        # `Compiler._scope_shared_names!`) is one name too.
                        m = match(r"^((?:Ptr\{)*)([A-Za-z_][A-Za-z0-9_]*(?:::[A-Za-z_][A-Za-z0-9_]*)*)(\}*)$", t)
                        m === nothing && return nothing
                        ptrs = count("Ptr{", m.captures[1])
                        ptrs == length(m.captures[3]) || return nothing
                        name = String(m.captures[2])
                        name in emitted_record_names || return nothing
                        jl = _sanitize_cpp_type_name(name)
                        jl == name && return nothing
                        is_record = haskey(dwarf_structs, name)
                        if !is_record
                            # An enum: emitted before every struct, under `jl`.
                            haskey(emitted_enum_layout, jl) || return ptrs > 0 ? m.captures[1] * "Cvoid" * m.captures[3] : :bytes
                            return m.captures[1] * jl * m.captures[3]
                        end
                        ptrs > 0 && return _resolve_forward_ptr(m.captures[1] * jl * m.captures[3], defined_struct_names)
                        (jl in defined_struct_names && (haskey(field_layouts, jl) || jl in jl_mutable)) || return :bytes
                        return jl
                    end

                    # The Julia type `julia_type` is written as in a field here,
                    # or `nothing` when this module cannot name it at this point.
                    _usable_field_type = function (julia_type::String)
                    # An array is usable when its element is. Peeled before any
                    # sanitizing, which folded `NTuple{2, ImVector<unsigned int>}`
                    # into one name nothing declares, and the element is checked
                    # like a bare field type: `NTuple{16, b2ContactRegister}` named
                    # a struct emitted later. Either one failed the module at load
                    # once DWARF gave such members a size.
                    am = match(r"^NTuple\{(\d+),\s*(.+)\}$", julia_type)
                    if am !== nothing
                        el = _usable_field_type(String(am.captures[2]))
                        el === nothing && return nothing
                        return el == am.captures[2] ? julia_type : "NTuple{$(am.captures[1]), $el}"
                    end
                    # A record or enum of the library the sanitizer renames,
                    # bare or under `Ptr{…}`: asked by its key, before the
                    # spelling is read as Julia's (`_library_field_type`).
                    lib = _library_field_type(julia_type)
                    lib === nothing || return lib === :bytes ? nothing : lib
                    # Sanitize member types that reference other structs with template syntax
                    # Only sanitize custom struct names, not built-in Julia types like NTuple
                    sanitized_type = julia_type

                    # Don't sanitize built-in Julia types (NTuple, Ptr{Cint}, etc.)
                    builtin_types = ["NTuple", "Ptr", "Cint", "Cuint", "Cintptr_t", "Cuintptr_t", "Cdouble", "Cfloat", "Clong", "Culong", "Cshort", "Cushort", "Cchar", "Cuchar", "Culonglong", "Clonglong", "Cvoid", "Csize_t", "Cptrdiff_t", "Cssize_t", "Cwchar_t", "Cstring", "Bool", "UInt8", "Int8", "UInt16", "Int16", "UInt32", "Int32", "UInt64", "Int64", "Int128", "UInt128", "Float32", "Float64", "ComplexF32", "ComplexF64"]
                    is_builtin = any(startswith(julia_type, bt) for bt in builtin_types)

                    if !is_builtin || occursin(r"[<>]", julia_type)
                        if occursin(r"Ptr\{[^}]+\}", julia_type)
                            # Extract type from Ptr{Type} for custom struct references
                            type_match = match(r"Ptr\{([^}]+)\}", julia_type)
                            if !isnothing(type_match)
                                inner_type = String(type_match.captures[1])
                                # Only sanitize if inner type is a custom struct (contains template chars)
                                if occursin(r"[<>]", inner_type)
                                    if _stl_internal(inner_type)
                                        # STL-internal inner type: use Ptr{Cvoid} — never defined
                                        sanitized_type = "Ptr{Cvoid}"
                                    else
                                        sanitized_inner = _sanitize_cpp_type_name(inner_type)
                                        sanitized_type = "Ptr{$sanitized_inner}"
                                    end
                                end
                            end
                        elseif occursin(r"[<>]", julia_type)
                            # Direct custom struct reference with template syntax
                            _stl_internal(julia_type) && return nothing
                            sanitized_type = _sanitize_cpp_type_name(julia_type)
                        end

                        # If the (now-sanitized) type refers to an STL-internal type that
                        # will be filtered out during struct generation, the member
                        # becomes bytes so the embedding struct remains valid Julia syntax.
                        sanitized_type == julia_type && _stl_internal(julia_type) && return nothing
                    end

                    # A pointer to an enum this module emitted keeps its type,
                    # under the enum's emitted name: enums precede structs in
                    # the file, so the name is defined.
                    let pm = match(r"^((?:Ptr\{)+)([A-Za-z_][A-Za-z0-9_]*)(\}+)$", sanitized_type)
                        if pm !== nothing && _is_enum_name(String(pm.captures[2]))
                            en = _sanitize_cpp_type_name(String(pm.captures[2]))
                            haskey(emitted_enum_base, en) && return pm.captures[1] * en * pm.captures[3]
                        end
                    end

                    # If the field is Ptr{X} and X hasn't been defined yet,
                    # substitute Ptr{Cvoid} to avoid UndefVarError (same ABI size).
                    sanitized_type = _resolve_forward_ptr(_chosen_spelling(sanitized_type), defined_struct_names)

                    # Same hazard for a BARE field type, and worse. `Ptr{X}` at
                    # least has a fixed width; a bare `x::T` needs T to exist at
                    # struct-definition time, so one undeclared name raises
                    # UndefVarError and takes the whole module with it. Structs
                    # skipped above as STL-internal or blocklisted never enter
                    # `defined_struct_names`, yet a field can still reference
                    # them: llama.cpp's `_Sp_alloc_shared_tag` had
                    # `_M_a::Ref_allocator_void` (from `const allocator<void>&`,
                    # '&' → "Ref" at line ~906) — declared nowhere, used once,
                    # and all 98k lines failed to load. Emission is topological,
                    # so "not yet defined" here means "cannot be used", not
                    # "defined later".
                    #
                    # Defined is not enough: the layout proof must be able to
                    # measure the field. A bitfield record or an opaque
                    # placeholder is a `mutable struct`, a reference where C has
                    # the value inline, and a forward declaration is an empty
                    # `struct X end`; neither is in `field_layouts`, the proof
                    # answered `:unknown`, and the fields went out unproven
                    # (llama.cpp's `llama_hparams`: 492 bytes for 29180). Named
                    # unions are in `jl_mutable`, so the proof measures them as
                    # the reference they are. Builtins match whole names: a
                    # prefix test took a struct named `BoolVector` for `Bool`.
                    (sanitized_type in builtin_types || startswith(sanitized_type, "Ptr{")) &&
                        return sanitized_type
                    sanitized_type in defined_struct_names &&
                        (haskey(field_layouts, sanitized_type) || sanitized_type in jl_mutable) &&
                        return sanitized_type
                    # An enum the module emitted, under the name it has there
                    # (a raw `Type` is emitted as `c_Type`). Enums precede
                    # structs in the file.
                    if _is_enum_name(sanitized_type)
                        en = _sanitize_cpp_type_name(sanitized_type)
                        haskey(emitted_enum_layout, en) && return en
                    end
                    return nothing
                    end

                    # The Julia field type a member is emitted as, and whether it
                    # stands in for the member's type as bytes. One function for
                    # the layout proof below and for the emission loop, so the proof
                    # checks exactly the fields that get written. A type this module
                    # cannot name here degrades to the member's DWARF size as a byte
                    # region, so the containing struct keeps its exact layout;
                    # pointer width only when the size is unknown. So does a type of
                    # another size than the member's: fmt's `arg_id_kind&` is
                    # spelled as its enum but is a pointer. (A named union keeps its
                    # reference; the proof measures that.)
                    _member_field = function (member)
                        m_size = get(member, "size", 0)
                        t = _usable_field_type(String(get(member, "julia_type", "Any")))
                        if t !== nothing && m_size > 0 && !(t in jl_mutable)
                            lay = _julia_field_layout(t, field_layouts, jl_mutable)
                            lay !== nothing && lay[1] != m_size && (t = nothing)
                        end
                        t === nothing || return (t, false)
                        return (m_size > 0 ? "NTuple{$m_size, UInt8}" : "Ptr{Cvoid}", true)
                    end
                    _member_field_type = member -> first(_member_field(member))

                    # Exact or opaque, never approximate — GeneratorC's
                    # `_resolve_exact_layout`, applied to the fields this struct
                    # would be emitted with. The field path puts `_pad_N` bytes in
                    # front of each member and trusts Julia to land it on its DWARF
                    # offset; natural alignment moves it anyway whenever C did not
                    # align it (`__attribute__((packed))`, `#pragma pack`). A packed
                    # `{char; int}` came out 8 bytes with the int at 4 instead of 5
                    # bytes with it at 1, so every read through a pointer, and every
                    # struct embedding it, was wrong. When the fields provably
                    # cannot reproduce the C layout, the byte blob below can.
                    field_plan = Tuple{String,Union{Int,Nothing}}[]
                    let cur = 0
                        for member in layout_members
                            ov = get(member, "offset", "0x0")      # parsed as the emission loop does
                            off = isnothing(ov) ? 0 : parse(Int, ov)
                            off > cur && push!(field_plan, ("NTuple{$(off - cur), UInt8}", nothing))
                            off > cur && (cur = off)
                            push!(field_plan, (String(_member_field_type(member)), off))
                            cur += get(member, "size", 0)
                        end
                        byte_size > cur && push!(field_plan, ("NTuple{$(byte_size - cur), UInt8}", nothing))
                    end
                    layout_proof = _prove_julia_layout(field_plan, byte_size, field_layouts, jl_mutable)
                    if layout_proof === :mismatch && byte_size > 0 && !isempty(members)
                        has_unresolvable = true
                    end
                    # A named union is `mutable`: as a field it is a reference
                    # where C has the union's bytes inline, so a record holding
                    # one is a blob. The proof measures the reference as a
                    # pointer, which an 8-byte union at an aligned offset fits
                    # (abi_fuzz unit 104: `R5`'s `m6::T4` made `R5` non-isbits,
                    # and C's bytes in it crashed the GC), so check by type.
                    _in_mutable = function (t)
                        while (am = match(r"^NTuple\{\d+,\s*(.+)\}$", t)) !== nothing
                            t = String(am.captures[1])
                        end
                        return t in jl_mutable
                    end
                    if byte_size > 0 && any(m -> _in_mutable(first(_member_field(m))), layout_members)
                        has_unresolvable = true
                    end

                    if has_unresolvable && byte_size > 0
                        member_count = length(members)
                        push!(blob_struct_names, julia_struct_name)
                        field_layouts[julia_struct_name] = (byte_size, 1)
                        blob_header_at = length(struct_chunks) + 1
                        push!(struct_chunks, """
                        # C++ struct: $struct_name ($member_count members, byte blob for ABI safety)
                        struct $julia_struct_name
                            _data::NTuple{$(byte_size), UInt8}
                        end

                        # Zero-initializer for $julia_struct_name
                        function $julia_struct_name()
                            return $julia_struct_name(ntuple(i -> 0x00, $byte_size))
                        end

                        """)

                        # Generate Base.getproperty accessor for named member access on byte-blob structs
                        _accessor_branches = String[]
                        # …and the matching writes. Built in the SAME loop off the
                        # same offset/type decision, so a member can never be
                        # readable but unsettable (see _blob_store_expr).
                        _setter_branches = String[]
                        _loadable_primitives = Dict(
                            "Cdouble" => ("Cdouble", 8), "Cfloat" => ("Cfloat", 4),
                            "Cint" => ("Cint", 4), "Cuint" => ("Cuint", 4),
                            "Clong" => ("Clong", sizeof(Clong)), "Culong" => ("Culong", sizeof(Culong)),
                            "Clonglong" => ("Clonglong", 8), "Culonglong" => ("Culonglong", 8),
                            "Cshort" => ("Cshort", 2), "Cushort" => ("Cushort", 2),
                            "Cchar" => ("Cchar", 1), "Cuchar" => ("Cuchar", 1),
                            "Csize_t" => ("Csize_t", 8), "Cptrdiff_t" => ("Cptrdiff_t", 8),
                            "Cssize_t" => ("Cssize_t", 8), "Bool" => ("Bool", 1),
                            "UInt8" => ("UInt8", 1), "Int8" => ("Int8", 1),
                            "UInt16" => ("UInt16", 2), "Int16" => ("Int16", 2),
                            "UInt32" => ("UInt32", 4), "Int32" => ("Int32", 4),
                            "UInt64" => ("UInt64", 8), "Int64" => ("Int64", 8),
                            "Float32" => ("Float32", 4), "Float64" => ("Float64", 8),
                        )
                        # Pre-compute in-context sizes for each member from offset gaps
                        _member_offsets = Int[]
                        for m in members
                            m_offset_str = get(m, "offset", nothing)
                            if isnothing(m_offset_str)
                                push!(_member_offsets, -1)
                            else
                                push!(_member_offsets, startswith(string(m_offset_str), "0x") ?
                                    parse(Int, string(m_offset_str)[3:end], base=16) :
                                    parse(Int, string(m_offset_str)))
                            end
                        end
                        # The name each member's branches answer: its C spelling,
                        # or the field namer's where that is not a symbol
                        # (`_vptr$Base` is `_vptr_Base`: `_blob_member_name`).
                        _blob_names = _blob_member_names(members, make_cpp_identifier)
                        member_records[julia_struct_name] = _member_record(:blob, members, _blob_names)
                        for (mi, m) in enumerate(members)
                            m_name = _blob_names[mi]
                            isnothing(m_name) && continue
                            m_offset = _member_offsets[mi]
                            m_offset < 0 && continue
                            m_julia_type = get(m, "julia_type", "")
                            m_c_type = strip(get(m, "c_type", ""))

                            # Compute available space for this member from offset gaps
                            next_offset = byte_size
                            for j in (mi+1):length(_member_offsets)
                                if _member_offsets[j] >= 0
                                    next_offset = _member_offsets[j]
                                    break
                                end
                            end
                            available_size = next_offset - m_offset

                            # Every getter reads the bytes through a `Ref` it
                            # holds and preserves (`buf`), as the setter does,
                            # and takes them with `getfield`. It read
                            # `pointer_from_objref(Ref(x._data))` under
                            # `GC.@preserve x`: the `Ref` was preserved by
                            # nothing, and where `x._data` (a call of this
                            # same method) inferred as a Union, as it does
                            # once a member is a mutable record, compiled code
                            # read a dead stack slot. box2d's
                            # `b2ClipVertex.v` was garbage from any function
                            # and right at top level (2026-11-29).
                            # Pointer types
                            if endswith(m_c_type, "*")
                                # Typed as a field of a struct is, once every
                                # type is written (`_type_blob_pointers!`): a
                                # record defined further down keeps its name.
                                _jt = String(m_julia_type)
                                _pm = match(r"^((?:Ptr\{)+)([^{}]+)(\}+)$", _jt)
                                _pt = "Ptr{Cvoid}"
                                if _jt == "Cstring"
                                    _pt = _blob_pointer_mark(_jt)
                                elseif _pm !== nothing && !_stl_internal(String(_pm.captures[2]))
                                    _pn = String(_pm.captures[2])
                                    _pn in emitted_record_names && (_pn = _sanitize_cpp_type_name(_pn))
                                    _pt = _blob_pointer_mark(_pm.captures[1] * _pn * _pm.captures[3])
                                end
                                push!(_accessor_branches, """
                                    if s === :$m_name
                                        buf = Ref(getfield(x, :_data))
                                        return GC.@preserve buf unsafe_load(Ptr{$_pt}(pointer_from_objref(buf) + $m_offset))
                                    end""")
                                push!(_setter_branches, _blob_store_expr(m_name, m_offset, :pointer))
                            # Primitive types we can unsafe_load directly
                            elseif haskey(_loadable_primitives, m_julia_type)
                                jt, _ = _loadable_primitives[m_julia_type]
                                push!(_accessor_branches, """
                                    if s === :$m_name
                                        buf = Ref(getfield(x, :_data))
                                        return GC.@preserve buf unsafe_load(Ptr{$jt}(pointer_from_objref(buf) + $m_offset))
                                    end""")
                                push!(_setter_branches, _blob_store_expr(m_name, m_offset, :primitive; julia_type=jt))
                            # An enum, as its field type.
                            elseif (_ft = _member_field(m); !_ft[2] && haskey(emitted_enum_layout, _ft[1]))
                                push!(_accessor_branches, """
                                    if s === :$m_name
                                        buf = Ref(getfield(x, :_data))
                                        return GC.@preserve buf unsafe_load(Ptr{$(_ft[1])}(pointer_from_objref(buf) + $m_offset))
                                    end""")
                                push!(_setter_branches, _blob_store_expr(m_name, m_offset, :primitive; julia_type=_ft[1]))
                            # An array: the tuple a struct of fields has there.
                            # An element that is a `mutable struct` of its bytes
                            # (a named union, a bitfield record) is built from
                            # them; any other mutable one has no accessor.
                            elseif _array_type_parts(m_julia_type) !== nothing
                                # (`_member_field` measures a mutable element as
                                # the reference a field would be, so that one is
                                # asked for by its type.)
                                _ap = _array_type_parts(something(_usable_field_type(String(m_julia_type)), ""))
                                _eb = _ap === nothing ? 0 : get(jl_byte_records, _ap[2], 0)
                                if _ap !== nothing && (_eb > 0 ? _ap[1] * _eb <= available_size :
                                                       !(_ap[2] in jl_mutable) && !last(_member_field(m)))
                                    (_g, _st) = _blob_array_branches("buf", m_name, m_offset, _ap[1], _ap[2]; elem_bytes = _eb)
                                    push!(_accessor_branches, _g)
                                    push!(_setter_branches, _st)
                                end
                            # Nested struct types — extract sub-blob
                            else
                                if _stl_internal(String(m_c_type))
                                    continue
                                end
                                m_sanitized = _sanitize_cpp_type_name(m_c_type)
                                # Any record member the module emits. This used to
                                # require a spelling sanitization changes (a template
                                # or scoped name), which was all this blob path met
                                # while it only served members of unknown size. A
                                # layout Julia cannot reproduce (`_prove_julia_layout`)
                                # lands here too, and its `b2Vec2` or named-union
                                # members had no accessor at all.
                                if !isempty(m_sanitized) && m_sanitized in defined_struct_names
                                    # Find the nested struct's byte_size using best_dwarf_key map
                                    nested_info = nothing
                                    best_key = get(best_dwarf_key, m_sanitized, nothing)
                                    if !isnothing(best_key) && haskey(dwarf_structs, best_key)
                                        nested_info = dwarf_structs[best_key]
                                    else
                                        # Fallback: search all structs for sanitized name
                                        # match. Of several, the smallest key: the first
                                        # one met followed the Dict's order.
                                        hit = nothing
                                        for sk in keys(dwarf_structs)
                                            k = String(sk)
                                            _sanitize_cpp_type_name(k) == m_sanitized &&
                                                (hit === nothing || k < hit) && (hit = k)
                                        end
                                        hit === nothing || (nested_info = dwarf_structs[hit])
                                    end
                                    if !isnothing(nested_info)
                                        nested_bs_str = get(nested_info, "byte_size", "0x0")
                                        nested_bs = isnothing(nested_bs_str) ? 0 :
                                            (startswith(string(nested_bs_str), "0x") ?
                                             parse(Int, string(nested_bs_str)[3:end], base=16) :
                                             parse(Int, string(nested_bs_str)))
                                        if nested_bs > 0
                                            if m_sanitized in blob_struct_names
                                                # Target is a byte-blob struct: its Julia bytes are
                                                # C's, so it is loaded whole.
                                                actual_size = min(nested_bs, available_size)
                                                if actual_size == nested_bs
                                                    push!(_accessor_branches, """
                                    if s === :$m_name
                                        buf = Ref(getfield(x, :_data))
                                        return GC.@preserve buf unsafe_load(Ptr{$m_sanitized}(pointer_from_objref(buf) + $m_offset))
                                    end""")
                                                    push!(_setter_branches, _blob_store_expr(m_name, m_offset, :blob_struct_full;
                                                        struct_name=m_sanitized, nested_size=nested_bs))
                                                else
                                                    push!(_accessor_branches, """
                                    if s === :$m_name
                                        buf = Ref(getfield(x, :_data))
                                        raw = GC.@preserve buf ntuple(i -> unsafe_load(Ptr{UInt8}(pointer_from_objref(buf) + $m_offset + i - 1)), $actual_size)
                                        padded = ntuple(i -> i <= $actual_size ? raw[i] : 0x00, $nested_bs)
                                        return $(m_sanitized)(padded)
                                    end""")
                                                    push!(_setter_branches, _blob_store_expr(m_name, m_offset, :blob_struct_partial;
                                                        struct_name=m_sanitized, nested_size=nested_bs, actual_size=actual_size))
                                                end
                                            elseif haskey(jl_byte_records, m_sanitized)
                                                # A named union or bitfield record is a `mutable
                                                # struct`; `unsafe_load(Ptr{T})` would read C's bytes
                                                # as an object reference (abi_fuzz X5). Build it from
                                                # its bytes, and store its bytes back.
                                                if nested_bs <= available_size
                                                    push!(_accessor_branches, """
                                    if s === :$m_name
                                        buf = Ref(getfield(x, :_data))
                                        bytes = GC.@preserve buf ntuple(i -> unsafe_load(Ptr{UInt8}(pointer_from_objref(buf) + $m_offset + i - 1)), $nested_bs)
                                        return $(m_sanitized)(bytes)
                                    end""")
                                                    push!(_setter_branches, _blob_store_expr(m_name, m_offset, :mutable_record;
                                                        struct_name=m_sanitized, nested_size=nested_bs))
                                                end
                                            else
                                                # Target is a normal typed struct — unsafe_load directly
                                                push!(_accessor_branches, """
                                    if s === :$m_name
                                        buf = Ref(getfield(x, :_data))
                                        return GC.@preserve buf unsafe_load(Ptr{$m_sanitized}(pointer_from_objref(buf) + $m_offset))
                                    end""")
                                                push!(_setter_branches, _blob_store_expr(m_name, m_offset, :typed_struct;
                                                    struct_name=m_sanitized))
                                            end
                                        end
                                    end
                                end
                            end
                        end
                        # An anonymous member's names, through the member.
                        _injected = _injected_members(members, struct_info, member_reach,
                                                      m -> _member_definition_cpp(m, dwarf_structs, best_dwarf_key),
                                                      make_cpp_identifier)
                        _setter_delegates = String[]
                        let answered = _branch_names(_accessor_branches)
                            filter!(e -> _blob_names[e.at] in answered, _injected)
                        end
                        for e in _injected
                            _holder = "getproperty(x, :$(_blob_names[e.at]))"
                            push!(_accessor_branches, """
                                    if s === :$(e.name)
                                        return $(e.read(_holder))
                                    end""")
                            e.write === nothing || push!(_setter_delegates, """
                                    if s === :$(e.name)
                                        return setproperty(x, :$(_blob_names[e.at]), $(e.write(_holder, "v")))
                                    end""")
                        end
                        member_reach[julia_struct_name] = _record_reach(_branch_names(_accessor_branches))
                        _note_members_left_out!(struct_chunks, blob_header_at, members, _accessor_branches;
                                                names = _blob_names)
                        blob_member_keys[julia_struct_name] = Dict{String,String}(
                            String(m["name"]) => n for (m, n) in zip(members, _blob_names) if n !== nothing)
                        _respelled = _member_respellings(filter(!isnothing, [get(m, "name", nothing) for m in members]),
                                                         String[e.raw for e in _injected], make_cpp_identifier; fields = false)
                        if !isempty(_accessor_branches)
                            # Each branch is column-0 text; indented here to sit
                            # in the function body (whitespace only).
                            accessor_code = join(vcat(_respelling_lines(_respelled),
                                replace(join(_accessor_branches, "\n"), r"^(?=.)"m => "    ")), "\n")
                            push!(struct_chunks, """
                            function Base.getproperty(x::$julia_struct_name, s::Symbol)
                                s === :_data && return getfield(x, :_data)
                            $accessor_code
                                Base.error("type $julia_struct_name has no field \$s")
                            end

                            """)
                            push!(struct_chunks, _propertynames_chunk(julia_struct_name, _branch_names(_accessor_branches)))
                            filter!(!isempty, _setter_branches)
                            setter_code = _blob_setter_chunk(julia_struct_name, _setter_branches, _setter_delegates;
                                                             respelled = _respelled)
                            if !isempty(setter_code)
                                push!(struct_chunks, setter_code)
                                blob_setters_emitted = true
                            end
                        end

                        continue
                    end

                    # Bytes over C data that holds a float or double, in a field
                    # written as bytes or inside a field's own record: a ccall
                    # classifies them INTEGER (`_crosses_small_blob`). An enum
                    # written as bytes is INTEGER in C as well.
                    _sse_under_bytes = any(layout_members) do member
                        jt = String(get(member, "julia_type", "Any"))
                        (ft, as_bytes) = _member_field(member)
                        as_bytes && return _type_has_sse(jt, dwarf_structs, _record_key, _is_enum_name)
                        while (am = match(r"^NTuple\{\d+,\s*(.+)\}$", ft)) !== nothing
                            ft = String(am.captures[1])
                        end
                        ft in sse_bytes_struct_names && return true
                        ft in blob_struct_names || return false
                        key = get(best_dwarf_key, ft, nothing)
                        return key === nothing || _type_has_sse(key, dwarf_structs, _record_key, _is_enum_name)
                    end
                    _sse_under_bytes && push!(sse_bytes_struct_names, julia_struct_name)

                    member_count = length(layout_members)
                    push!(struct_chunks, """
                    # C++ struct: $struct_name ($member_count members)
                    struct $julia_struct_name
                    """)
                    
                    current_offset = 0
                    pad_idx = 0
                    # The fields the library's own members are, so the padding
                    # this struct adds takes a name beside them (`_own_field_name`).
                    # Two members one field name would hold each keep their own
                    # (`_twin_member_fields`).
                    _twins = _twin_member_fields([String(get(m, "name", "unknown")) for m in layout_members], make_cpp_identifier)
                    _field_of = _member_field_namer(_twins, make_cpp_identifier)
                    isempty(_twins) || (blob_member_keys[julia_struct_name] = _twins)
                    member_fields = Set{String}(_field_of(String(get(m, "name", "unknown"))) for m in layout_members)

                    # The `std::string` members among the fields, with how each is
                    # read (`_string_member_reader`): they are fields of bytes.
                    text_fields = Tuple{String,Any}[]
                    record_fields = Any[]
                    for member in layout_members
                        member_name = get(member, "name", "unknown")
                        julia_type = get(member, "julia_type", "Any")
                        
                        offset_val = get(member, "offset", "0x0")
                        offset = isnothing(offset_val) ? 0 : parse(Int, offset_val)
                        
                        # Insert padding if needed
                        if offset > current_offset
                            pad_size = offset - current_offset
                            push!(struct_chunks, "    $(_own_field_name("_pad_$(pad_idx)", member_fields))::NTuple{$(pad_size), UInt8}\n")
                            pad_idx += 1
                            current_offset = offset
                        end

                        # Sanitize member name for Julia (replace invalid characters and keywords)
                        sanitized_name = _field_of(member_name)

                        sanitized_type = _member_field_type(member)
                        # A factory class this field names must be defined
                        # before this record (`idiomatic_early_slot`).
                        for tm in eachmatch(r"[A-Za-z_][A-Za-z0-9_]*", sanitized_type)
                            haskey(idiomatic_classes, tm.match) && push!(idiomatic_named_early, tm.match)
                        end

                        push!(struct_chunks, "    $sanitized_name::$sanitized_type\n")
                        push!(record_fields, (String(sanitized_name), sanitized_type, member))
                        if occursin(r"^NTuple\{\d+, UInt8\}$", sanitized_type)
                            text_reader = _string_member_reader(String(get(member, "c_type", "")),
                                                                Int(get(member, "size", 0)), record_abi)
                            text_reader === nothing || push!(text_fields, (String(sanitized_name), text_reader))
                        end
                        
                        # Update current offset
                        member_size = get(member, "size", 0)
                        # If size is 0 (e.g. unknown type), we can't reliably track offset
                        # But typically we rely on the next member's offset to insert padding
                        current_offset += member_size
                    end

                    # Add trailing padding if the struct size from DWARF is larger than the final offset
                    if byte_size > current_offset
                        pad_size = byte_size - current_offset
                        push!(struct_chunks, "    $(_own_field_name("_pad_tail", member_fields))::NTuple{$(pad_size), UInt8}\n")
                    end
                    struct_member_fields[julia_struct_name] = member_fields
                    layout_proof isa Tuple && (field_layouts[julia_struct_name] = layout_proof)
                    member_records[julia_struct_name] = _member_record(:fields, record_fields)

                    push!(struct_chunks, """
                    end

                    # Zero-initializer for $julia_struct_name
                    function $julia_struct_name()
                        ref = Ref{$julia_struct_name}()
                        GC.@preserve ref begin
                            ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), Base.unsafe_convert(Ptr{Cvoid}, ref), 0, sizeof($julia_struct_name))
                        end
                        return ref[]
                    end

                    """)
                    if !isempty(text_fields)
                        push!(struct_chunks, _text_members_chunk(julia_struct_name, text_fields))
                        text_member_structs[julia_struct_name] = String[f for (f, _) in text_fields]
                    end
                    # An anonymous member's names are this record's, as in C
                    # (GeneratorC's `_inject`), where the field that holds it has
                    # its type.
                    _inject = Tuple{String,String,String,String}[]
                    _injected = _injected_members(layout_members, struct_info, member_reach,
                                                  m -> _member_definition_cpp(m, dwarf_structs, best_dwarf_key),
                                                  make_cpp_identifier)
                    filter!(e -> e.write !== nothing && !last(_member_field(layout_members[e.at])), _injected)
                    for e in _injected
                        _f = _field_of(String(layout_members[e.at]["name"]))
                        push!(_inject, (e.name, _f, e.read("getfield(x, :$_f)"), e.write("getfield(x, :$_f)", "v")))
                    end
                    _respelled = _member_respellings([String(get(m, "name", "unknown")) for m in layout_members],
                                                     String[e.raw for e in _injected], _field_of; fields = true)
                    let _g = _field_getproperty_chunk(julia_struct_name, _respelled, _inject)
                        isempty(_g) || push!(struct_chunks, _g)
                    end
                    let _n = _listed_names(_respelled, first.(_inject))
                        isempty(_n) || push!(struct_chunks, _propertynames_chunk(julia_struct_name, _n))
                    end
                    member_reach[julia_struct_name] = _record_reach(vcat(
                        String[_blob_member_name(String(get(m, "name", "unknown")), make_cpp_identifier) for m in layout_members],
                        first.(_inject)))
                    # The setters a byte blob gets, so a record keeps them when
                    # the struct emitter can lay it out instead.
                    push!(struct_chunks, _field_setter_chunk(julia_struct_name; respelled = _respelled, injected = _inject))
                    field_setters_emitted = true
                    blob_setters_emitted = true
                else
                    # A record with no member anywhere a field could come from:
                    # an empty class (a stateless functor, a tag), or one whose
                    # bases are all virtual. Its bytes, at its DWARF size, so
                    # `STRUCT_SIZES` and `sizeof` agree and a holder measures it
                    # right; the 8-byte placeholder stays only for a record whose
                    # size the metadata does not know.
                    byte_size = _metadata_int(get(struct_info, "byte_size", "0"), 0)
                    if byte_size > 0
                        push!(blob_struct_names, julia_struct_name)
                        field_layouts[julia_struct_name] = (byte_size, 1)
                        push!(struct_chunks, """
                        # C++ struct: $struct_name (no data members, $byte_size byte(s))
                        struct $julia_struct_name
                            _data::NTuple{$(byte_size), UInt8}
                        end

                        # Zero-initializer for $julia_struct_name
                        function $julia_struct_name()
                            return $julia_struct_name(ntuple(i -> 0x00, $byte_size))
                        end

                        """)
                    else
                        push!(struct_chunks, """
                        # Opaque struct: $struct_name (no member info available)
                        mutable struct $julia_struct_name
                            data::NTuple{8, UInt8}  # Placeholder
                        end

                        """)
                    end
                end
            else
                # No DWARF info available - generate opaque struct
                push!(struct_chunks, """
                # Opaque struct: $struct_name (no DWARF info)
                mutable struct $julia_struct_name
                    data::NTuple{32, UInt8}  # Placeholder - compile with -g for member info
                end

                """)
            end
        end

        merge!(jl_layouts, pointee_layouts)       # what every type measures as, from here on

        push!(struct_chunks, "\n")
        let names = union(_typed_return_names(join(struct_chunks)), _pending_enum_type_names(enum_chunks),
                          _imported_value_type_names(dwarf_structs, _sanitize_cpp_type_name))
            foreach(c -> _type_blob_pointers!(c, names), (struct_chunks, union_accessor_chunks, added_union_accessors))
        end
    end

    # =============================================================================
    # GLOBAL VARIABLES GENERATION
    # =============================================================================
    
    global_vars = get(metadata, "globals", Dict())
    func_chunks = String[]
    
    if !isempty(global_vars)
        push!(func_chunks, """
        # =============================================================================
        # Global Variables
        # =============================================================================

        """)
        
        # The types a value accessor may load: what Julia binds itself, and the
        # records and enums this module emits other than a mutable one, which
        # `unsafe_load` would read as an object reference (abi_fuzz X5).
        holdable = _typed_return_names(join(struct_chunks))
        union!(holdable, _imported_value_type_names(dwarf_structs, _sanitize_cpp_type_name))
        union!(holdable, _pending_enum_type_names(enum_chunks))
        union!(holdable, _defined_type_names(join(c for c in enum_chunks if c isa String)))
        union!(holdable, setdiff(_BUILTIN_JULIA_SPELLINGS, ("Any", "Nothing", "Ref")), ("NTuple",))

        # A template spelling is no Julia type; its struct's name is.
        value_type(t) = _is_julia_type_spelling(t) ? t : _sanitize_cpp_type_name(t)
        holds(t) = all(m -> m.match in holdable, eachmatch(r"[A-Za-z_][A-Za-z0-9_]*", t))
        # Instances of variable templates two of which have one Julia name.
        unbound = _unbound_template_instances(global_vars, g -> holds(value_type(get(g, "julia_type", "Any"))))
        _report_unbound_template_instances(global_vars, unbound)

        # Sorted: `globals` is a metadata Dict, iterated in hash order.
        for var_name in sort!(collect(keys(global_vars)); by = string)
            haskey(unbound, var_name) && continue
            var_info = global_vars[var_name]
            julia_type = get(var_info, "julia_type", "Any")
            # The key is the symbol the loader binds (`_ZN3cfg5depthE`); the
            # accessor is named for the qualified name, scope first, the way a
            # method is (`cfg_depth`, `geo_Vec3_live_count`). Metadata older
            # than `symbol` and `scope` keys a global by its name.
            symbol = _global_symbol(var_name, var_info)
            scope = _without_build_directory(String(something(get(var_info, "scope", ""), "")))
            bare = _without_build_directory(String(get(var_info, "name", var_name)))
            qualified = something(_template_instance_label(scope, bare, symbol),
                                  isempty(scope) ? bare : scope * "::" * bare)
            # The value and the pointer accessor are screened apart, both named
            # from the library's spelling (GeneratorC's loop says why).
            base_name = _global_accessor_name(scope, bare, symbol)
            screen_src = isempty(scope) ? var_name : symbol
            safe_name = _screened_function_name(base_name, screen_src)
            ptr_name = _screened_function_name(base_name * "_ptr", screen_src)
            sym_expr = Base.isidentifier(symbol) ? ":$symbol" : "Symbol($(repr(symbol)))"

            # ...and the TYPE too. Only the name was sanitized here, so a global
            # whose type is a C++ template kept its raw spelling and was emitted
            # into four identifier positions below (`::$julia_type` twice and two
            # cglobal args). llama.cpp's `unicode_ranges_nfd` is typed
            # `initializer_list<range_nfd>`, and the `<` made the whole module a
            # syntax error. `_assert_wrapper_loadable` deliberately does not look
            # at these positions — they are lazy, so an *undeclared* type there
            # costs one function — but a malformed one is a parse error and costs
            # everything, which is why the parse guard is the complement.
            # Residual, accepted: if the sanitized name is not a type this module
            # declares, these two accessors throw when called. One function, not
            # 98k lines.
            julia_type = value_type(julia_type)

            # A type the wrapper cannot hold by value (`std::string`, a type
            # this module does not emit, `Any`) gets the raw pointer only: a
            # value accessor typed with it threw on the call, or read the
            # bytes as a Julia object.
            # A thread-local global is read through the accessor the build
            # compiled for it, in the calling thread (`_thread_local_global_chunk`).
            if _is_thread_local_global(var_info)
                value = holds(julia_type)
                push!(func_chunks, _thread_local_global_chunk(value ? safe_name : nothing, ptr_name,
                                                              qualified, julia_type, var_info))
                value && push!(exports, safe_name)
                push!(exports, ptr_name)
                continue
            end

            if !holds(julia_type)
                push!(func_chunks, """
                \"""
                    $(ptr_name)()

                Get pointer to global variable `$qualified` (no Julia value type: raw pointer only).
                \"""
                function $(ptr_name)()::Ptr{Cvoid}
                    return cglobal(($sym_expr, LIBRARY_PATH))
                end

                """)
                push!(exports, ptr_name)
                continue
            end

            # 1. Accessor for the value (read-only)
            # Only for simple types or pointers, struct values might be tricky
            # We use unsafe_load on the pointer

            push!(func_chunks, """
            \"""
                $safe_name()

            Get value of global variable `$qualified`.
            \"""
            function $safe_name()::$julia_type
                ptr = cglobal(($sym_expr, LIBRARY_PATH), $julia_type)
                return unsafe_load(ptr)
            end

            \"""
                $(ptr_name)()

            Get pointer to global variable `$qualified`.
            \"""
            function $(ptr_name)()::Ptr{$julia_type}
                return cglobal(($sym_expr, LIBRARY_PATH), $julia_type)
            end

            """)

            push!(exports, safe_name)
            push!(exports, ptr_name)
        end
        
        push!(func_chunks, "\n")
    end

    # Function wrappers

    # 2. Generate Managed Types
    managed_chunks = String[]
    # =============================================================================
    # MI / VIRTUAL-INHERITANCE UPCAST HELPERS (base-subobject pointer adjustment)
    # =============================================================================
    # A method inherited from a non-primary base expects `this` to point at the
    # base SUBOBJECT, not the derived object's start. Emit <Derived>_as_<Base>
    # helpers for every class where an upcast is non-trivial:
    #   - static Itanium offsets for non-virtual bases (MI), and
    #   - DYNAMIC adjustment for virtual bases: the vbase offset is
    #     vtable-resident (a standalone Left and a Left-inside-Diamond place
    #     VBase at different offsets), so the helper reads the object's vptr
    #     and the vbase-offset entry below the vtable address point at
    #     runtime. The same helper is correct for every dynamic type.
    # Transitive virtual bases (Diamond -> Left -> virtual VBase) compose:
    # static-adjust to the intermediate base, dynamic from there.
    # Each upcast helper as (name, class key, base spelling), for the names the
    # old rule gave them (`_legacy_derived_aliases`).
    upcast_pairs = Tuple{String,String,String}[]
    let upcast_seen = Set{String}(), upcast_chunks = String[]
        # Walk a class's base DAG collecting every reachable upcast target:
        # (base_type, :static, accumulated_offset, 0) for non-virtual chains,
        # (base_type, :virtual, static_prefix, vbase_vtable_offset) at virtual
        # edges (no recursion past those — positions beyond are dynamic too).
        function _collect_upcasts!(acc, s_name, static_off, visited)
            haskey(dwarf_structs, s_name) || return
            s_name in visited && return
            push!(visited, s_name)
            for base in get(dwarf_structs[s_name], "base_classes", [])
                base isa Dict || continue
                bt = replace(get(base, "type", ""), r"^(class|struct)\s+" => "")
                isempty(bt) && continue
                if get(base, "virtual", false) == true
                    vboff = get(base, "vbase_vtable_offset", nothing)
                    if vboff isa Integer && Int(vboff) != 0
                        push!(acc, (bt, :virtual, static_off, Int(vboff)))
                    else
                        # No usable vbase-offset, in either spelling the two
                        # producers use for "I could not parse it":
                        #   * Compiler/ParseDwarfDump.jl omits the key entirely -> nothing
                        #   * DWARFParser.jl leaves its pushed default -> 0
                        # 0 is independently impossible: the vbase-offset entry
                        # always sits BELOW the vtable address point, so any
                        # genuinely parsed value is negative.
                        #
                        # This used to be an @debug and fall through, which
                        # silently dropped the upcast helper — the wrapper then
                        # had no way to reach the virtual base at all, with no
                        # diagnostic at default log level. Fail loud instead.
                        # Both parsers handle DW_OP_constu and DW_OP_lit<N>;
                        # an unhandled form (DW_OP_const1u, DW_OP_consts, ...)
                        # lands here.
                        error("$(s_name): virtual base $(bt) has no usable " *
                              "vbase-offset (got $(repr(vboff))). The " *
                              "DW_AT_data_member_location expression on this " *
                              "inheritance edge was not parsed, so the upcast " *
                              "helper cannot be emitted. Check for an unhandled " *
                              "DW_OP form in Compiler/ParseDwarfDump.jl's readelf parser and " *
                              "DWARFParser.jl's llvm-dwarfdump parser — both " *
                              "must recognise the spelling.")
                    end
                else
                    off = get(base, "offset", 0)
                    off = off isa Integer ? Int(off) : 0
                    push!(acc, (bt, :static, static_off + off, 0))
                    _collect_upcasts!(acc, bt, static_off + off, visited)
                end
            end
        end

        for (s_name, s_info) in sort(collect(dwarf_structs), by = first)
            _imported(s_name) && continue
            bases = get(s_info, "base_classes", [])
            (bases isa Vector && !isempty(bases)) || continue

            acc = Tuple{String,Symbol,Int,Int}[]
            _collect_upcasts!(acc, s_name, 0, Set{String}())
            # Only emit when an upcast is non-trivial: a static base at a
            # non-zero offset (MI) or any virtual base. Plain offset-0 SI
            # chains need no helper.
            any(t -> (t[2] == :static && t[3] != 0) || t[2] == :virtual, acc) || continue

            d_name = replace(_sanitize_cpp_type_name(s_name), r"[^a-zA-Z0-9_]" => "_")
            # The address of the object `obj` holds: every way a caller holds
            # one when the class has a Julia type (`JITManager.object_address`:
            # a `Ptr`, a `Ref`, an object a call returned, a smart pointer by
            # what it points at, a `Managed` object, a factory struct), else a
            # `Ptr` or a `.handle`, as the helper always took it.
            d_typed = _sanitize_cpp_type_name(s_name) in defined_struct_names
            address = d_typed ? "RepliBuild.JITManager.object_address($(_sanitize_cpp_type_name(s_name)), obj)" :
                                "(obj isa Ptr ? Ptr{Cvoid}(obj) : Ptr{Cvoid}(obj.handle))"
            accepts = d_typed ?
                "Accepts a `Ptr`, a `Ref` of the struct, an object a call returned, a\n" *
                "smart pointer (by the object it points at), a `Managed` object or a\n" *
                "factory struct. The pointer is into `obj`: keep `obj` alive while you use\n" *
                "it (`GC.@preserve obj`)." :
                "Accepts a raw `Ptr` or any wrapper with a `.handle` field."
            for (base_type, kind, static_off, vboff) in acc
                b_name = replace(_sanitize_cpp_type_name(base_type), r"[^a-zA-Z0-9_]" => "_")
                fn = "$(d_name)_as_$(b_name)"
                fn in upcast_seen && continue
                push!(upcast_seen, fn)
                push!(upcast_pairs, (fn, String(s_name), String(base_type)))
                # The base's typed pointer where the module has a type for it.
                b_jn = _sanitize_cpp_type_name(base_type)
                ret = b_jn in defined_struct_names ? "Ptr{$(b_jn)}" : "Ptr{Cvoid}"

                if kind == :static
                    push!(upcast_chunks, """
                    \"\"\"
                        $(fn)(obj) -> $(ret)

                    Upcast a `$(s_name)` to its `$(base_type)` base subobject
                    (+$(static_off) bytes, static Itanium layout). $(accepts)
                    Pass the result as `this` when calling `$(base_type)` methods on a
                    `$(s_name)` object, or where a `$(base_type)` is taken.
                    \"\"\"
                    function $(fn)(obj)::$(ret)
                        p = $(address)
                        return p + $(static_off)
                    end
                    export $(fn)

                    """)
                else
                    prefix = static_off == 0 ? "" : " + $(static_off)"
                    push!(upcast_chunks, """
                    \"\"\"
                        $(fn)(obj) -> $(ret)

                    Upcast a `$(s_name)` to its VIRTUAL base `$(base_type)`. The
                    subobject's offset is dynamic (it depends on the most-derived
                    type), so this reads the object's vtable at runtime: the
                    vbase-offset entry lives $(vboff) bytes from the vtable
                    address point. Correct for every dynamic type — a standalone
                    `$(s_name)` and one embedded in a more-derived object resolve
                    different offsets through the same code. $(accepts)
                    \"\"\"
                    function $(fn)(obj)::$(ret)
                        p = $(address)$(prefix)
                        vptr = unsafe_load(Ptr{Ptr{Int64}}(p))
                        return p + unsafe_load(vptr + $(vboff))
                    end
                    export $(fn)

                    """)
                end
            end
        end
        if !isempty(upcast_chunks)
            push!(struct_chunks, """
            # =============================================================================
            # MI / Virtual-Inheritance Upcast Helpers (base-subobject adjustment)
            # =============================================================================

            """)
            append!(struct_chunks, upcast_chunks)
        end
    end

    # The functions the build compiled that make an object with `new`
    # (`heap_constructor` in the metadata), by class, under the Julia name the
    # function loop gives them: `Managed<X>(args…)` forwards to them.
    heap_ctors = Dict{String,Vector{String}}()      # struct key -> Julia names
    for func in functions
        h = get(func, "heap_constructor", nothing)
        h isa AbstractDict || continue
        cls = String(get(h, "class", ""))
        cls in struct_types || continue
        n = _julia_function_name(String(func["name"]), String(func["mangled"]))
        n in get!(() -> String[], heap_ctors, cls) || push!(heap_ctors[cls], n)
    end
    # A base whose Julia type is a factory class's owning struct is defined
    # after this section, unless a record's field named it (it is then in the
    # early slot): a method naming it here would not load (pv.h's `Animal`
    # under `Dog`). Such an object still passes through a thunk, which asks
    # for `Ptr{Cvoid}`.
    _base_defined_here(b) = !haskey(idiomatic_classes, b) || b in idiomatic_named_early
    heap_owned = String[]                           # classes `Managed<X>(args…)` makes
    heap_unowned = String[]                         # classes made with `new` that no Managed type owns

    if !isempty(deleters)
        push!(managed_chunks, """
        # =============================================================================
        # Managed Types (Auto-Finalizers)
        # =============================================================================
        # Each owns the C++ object its handle points at, and ends it when Julia
        # collects it, or at once with `RepliBuild.release!(x)`; a released one
        # is ended once, and passing it on is an error.

        @noinline _rb_released(x) = Base.throw(Base.ArgumentError(
            Base.string("this C++ object (", Base.typeof(x), ") was released with RepliBuild.release!, and is no longer an object")))

        """)
        
        # Sorted: `deleters` is a Dict, and its order is the hash order of the
        # class names, which changes with the Julia release.
        for s_name in sort!(collect(keys(deleters)))
            deleter = deleters[s_name]
            if haskey(override_classes, s_name)
                jn = _sanitize_cpp_type_name(s_name)
                c = override_classes[s_name]
                # Whether it owns an object given by its pointer, the one `new` made included.
                adopts = !(s_name in override_only) || c["ends_any"] == true
                hn = s_name in deleting_dtors && adopts ? get(heap_ctors, s_name, nothing) : nothing
                chunk = _override_managed_chunk(c, jn, deleters_mangled[s_name],
                                                adopts,
                                                hn === nothing ? nothing : first(hn),
                                                String[b for b in _primary_bases(s_name) if _base_defined_here(b)])
                push!(haskey(idiomatic_classes, jn) || haskey(idiomatic_classes, s_name) ? override_late : managed_chunks, chunk)
                continue
            end
            # Skip: a full idiomatic wrapper will be generated for this class
            (haskey(idiomatic_classes, s_name) ||
             haskey(idiomatic_classes, _sanitize_cpp_type_name(s_name))) && continue
            # Sanitize names
            safe_s_name = _sanitize_cpp_type_name(s_name)
            
            managed_name = "Managed$safe_s_name"
            
            # Use the mangled symbol for ccall (demangled names like ~Foo are invalid Julia symbols)
            deleter_sym = get(deleters_mangled, s_name, deleter)
            
            # Generate mutable struct with finalizer
            push!(managed_chunks, """
            mutable struct $managed_name
                handle::Ptr{$safe_s_name}
                
                function $managed_name(ptr::Ptr{$safe_s_name})
                    if ptr == C_NULL
                        Base.error("Cannot wrap NULL pointer in $managed_name")
                    end
                    obj = new(ptr)
                    finalizer(obj) do x
                        # Call deleter: $deleter_sym(x.handle), unless released
                        x.handle == C_NULL && return
                        ccall((:$deleter_sym, LIBRARY_PATH), Cvoid, (Ptr{$safe_s_name},), x.handle)
                    end
                    return obj
                end
            end

            # End it now: the finalizer then ends nothing
            function RepliBuild.release!(x::$managed_name)
                h = x.handle
                h == C_NULL && return nothing
                x.handle = Ptr{$safe_s_name}(C_NULL)
                ccall((:$deleter_sym, LIBRARY_PATH), Cvoid, (Ptr{$safe_s_name},), h)
                return nothing
            end

            # Allow passing Managed object to ccall expecting Ptr
            unsafe_convert(::Type{Ptr{$safe_s_name}}, obj::$managed_name) =
                (h = obj.handle; h == C_NULL && _rb_released(obj); h)
            # ... and to a call through a thunk, which asks an owning object for an
            # untyped pointer (`JITManager.pointer_arg`): a base class's `this` takes it too
            unsafe_convert(::Type{Ptr{Cvoid}}, obj::$managed_name) =
                (h = obj.handle; h == C_NULL && _rb_released(obj); Ptr{Cvoid}(h))
            
            export $managed_name

            """)
            # Made with C++ `new` (the build's `_rb_new_<X>` functions, the
            # class's own `operator new`) and owned here: only where what ends
            # it is `delete` (the deleting destructor, or the build's), never a
            # library deleter, which frees what the library allocated its way.
            hn = get(heap_ctors, s_name, nothing)
            if hn !== nothing
                if s_name in deleting_dtors
                    push!(heap_owned, safe_s_name)
                    push!(managed_chunks, """
                    \"\"\"
                        $managed_name(args...) -> $managed_name

                    Make a C++ `$(s_name)` with `new` (its own `operator new`) from `args`, as
                    its constructors take them (`$(join(hn, "`, `"))`: one per constructor,
                    and per call that leaves default arguments out), owned by this object:
                    it is deleted when Julia collects it, or at `RepliBuild.release!(x)`.
                    It passes wherever C++ takes a `$(s_name)*` or a `$(s_name)&`.
                    \"\"\"
                    $managed_name(args...) = $managed_name($(first(hn))(args...))

                    # Where C++ takes a reference to it, and a pointer to a base it begins with
                    Base.cconvert(::Type{Ref{$safe_s_name}}, obj::$managed_name) = obj
                    unsafe_convert(::Type{Ref{$safe_s_name}}, obj::$managed_name) =
                        (h = obj.handle; h == C_NULL && _rb_released(obj); h)
                    $(join(["unsafe_convert(::Type{Ptr{$b}}, obj::$managed_name) =\n    (h = obj.handle; h == C_NULL && _rb_released(obj); Ptr{$b}(h))\n" for b in _primary_bases(s_name) if _base_defined_here(b)]))
                    """)
                else
                    push!(heap_unowned, safe_s_name)
                end
            end
        end
        
        append!(struct_chunks, managed_chunks)
    end
    let plain = get(heap_meta, "plain", Any[])
        if !isempty(foreign_bases)
            fb = ["$(k) (base $(join(foreign_bases[k], ", ")))" for k in sort!(collect(keys(foreign_bases)))]
            println("  wrap: $(length(fb)) class(es) derive from a base named like another type of this module, ",
                    "which is not that base: no conversion to it and none of its members: ",
                    join(first(fb, 8), ", "), length(fb) > 8 ? ", …" : "")
        end
        isempty(heap_owned) || println("  wrap: $(length(heap_owned)) class(es) made with C++ new by their Managed type ",
                                       "(`Managed<X>(args...)`): ", join(first(sort(heap_owned), 8), ", "),
                                       length(heap_owned) > 8 ? ", …" : "")
        isempty(heap_unowned) || println("  wrap: $(length(heap_unowned)) class(es) made with C++ new that no Managed type ",
                                         "owns (its library's own deleter frees them, or it has none): ",
                                         join(first(sort(heap_unowned), 8), ", "), length(heap_unowned) > 8 ? ", …" : "")
        _report_unasked_classes(heap_meta)
        isempty(plain) || println("  wrap: $(length(plain)) class(es) are plain data, made as Julia values, not with new: ",
                                  join(first(sort(String[String(x) for x in plain]), 8), ", "), length(plain) > 8 ? ", …" : "")
    end

    # =============================================================================
    # IDIOMATIC CLASS WRAPPERS  (High-level Julian API — sits on top of raw FFI)
    # =============================================================================
    # For every C++ class that has:
    #   - ≥1 factory function (pointer-returning) identified in the scan above
    #   - A finalizer that frees what they return (a library deleter function, or
    #     the deleting destructor of a class nothing derives from)
    # we emit:
    #   1. A `mutable struct ClassName { handle::Ptr{Cvoid} }` with inner constructors
    #      that call the raw factory function and attach a GC finalizer.
    #   2. An `unsafe_convert` for transparent use in raw FFI calls.
    #   3. Proxy methods `method(obj::ClassName, ...) = GC.@preserve obj ClassName_method(obj.handle, ...)`.
    if !isempty(idiomatic_classes)
        push!(struct_chunks, """
        # =============================================================================
        # Idiomatic Class Wrappers
        # =============================================================================
        # High-level Julian structs wrapping C++ objects via opaque pointer handles.
        # Memory is automatically managed: when the last reference is dropped,
        # Julia's GC frees the C++ object (each struct's docstring says how).

        """)

        early_types = String[]
        for cls_nm in sort(collect(keys(idiomatic_classes)))
            cls_info    = idiomatic_classes[cls_nm]
            deleter_sym = cls_info["deleter"]
            deleter_doc = escape_string(cls_info["deleter_doc"], '$')
            factories   = cls_info["factories"]
            # A record's field names this class: its type goes ahead of every
            # record and its constructors become outer ones here
            # (`_idiomatic_early_type`). They cannot go with it: a constructor's
            # argument types are evaluated where it is defined, and a factory
            # may take a record, even the one holding the pointer.
            early = cls_nm in idiomatic_named_early

            # One constructor per factory function. A dispatch signature that
            # several factories share is no factory's positional constructor:
            # each of them is called by name (`_factory_ctor_plan`).
            ctor_blocks = String[]
            plan = _factory_ctor_plan(factories, _sanitize_julia_fn; is_enum = t -> haskey(emitted_enum_base, String(t)))
            let shared = sort!(unique!([e.factory for e in plan if e.tagged]))
                if !isempty(shared)
                    println("  wrap: class $cls_nm has factories sharing a constructor signature, ",
                            "each called by name as $cls_nm(Val(:<factory>), …): ", join(shared, ", "))
                end
            end
            factory_doc = _factory_ctor_doc(cls_nm, plan)

            for e in plan
                fac_jl   = e.factory
                # The early type's own constructor takes this tag (`_IDIOMATIC_ADOPT`).
                e.tagged && fac_jl == "_rb_adopt" &&
                    Base.error("factory `_rb_adopt` of $cls_nm: the name is the factory class's own constructor tag")
                call_sig = join(e.passed, ", ")
                # A shared signature takes the factory's name first, as a `Val`.
                param_sig = e.tagged ?
                    join(["::Base.Val{:$(fac_jl)}"; e.sig_parts], ", ") :
                    join(e.sig_parts, ", ")

                push!(ctor_blocks, early ? """
                function $cls_nm($param_sig)
                    handle = $fac_jl($call_sig)
                    Ptr{Cvoid}(handle) == C_NULL && Base.error("$cls_nm: constructor returned NULL (allocation failed)")
                    obj = $cls_nm($_IDIOMATIC_ADOPT, Ptr{Cvoid}(handle))
                    finalizer(obj) do o
                        ccall((:$deleter_sym, LIBRARY_PATH), Cvoid, (Ptr{Cvoid},), o.handle)
                    end
                    return obj
                end""" : """
                    function $cls_nm($param_sig)
                        handle = $fac_jl($call_sig)
                        Ptr{Cvoid}(handle) == C_NULL && Base.error("$cls_nm: constructor returned NULL (allocation failed)")
                        obj = new(Ptr{Cvoid}(handle))
                        finalizer(obj) do o
                            ccall((:$deleter_sym, LIBRARY_PATH), Cvoid, (Ptr{Cvoid},), o.handle)
                        end
                        return obj
                    end""")
            end

            # No usable constructors: no type, unless a field names it.
            isempty(ctor_blocks) && !early && continue

            ctors_str = join(ctor_blocks, "\n")

            if early
                push!(early_types, _idiomatic_early_type(cls_nm, deleter_doc; factory_doc = factory_doc))
                push!(struct_chunks, """
                # Constructors of $cls_nm. Its type is defined ahead of the records,
                # since a record's field names it (Idiomatic Class Types).
                $ctors_str

                # Allow passing a $cls_nm directly to raw FFI functions expecting a pointer.
                Base.unsafe_convert(::Type{Ptr{Cvoid}}, obj::$cls_nm) = obj.handle
                Base.unsafe_convert(::Type{Ptr{$cls_nm}}, obj::$cls_nm) = Ptr{$cls_nm}(obj.handle)

                """)
                push!(exports, cls_nm)
                continue
            end

            push!(struct_chunks, """
            \"\"\"
                $cls_nm

            Idiomatic Julia wrapper for C++ class `$cls_nm`.
            Memory is automatically managed: when Julia's GC collects this object,
            its finalizer $deleter_doc.$factory_doc
            \"\"\"
            mutable struct $cls_nm
                handle::Ptr{Cvoid}
            $ctors_str
            end

            # Allow passing a $cls_nm directly to raw FFI functions expecting a pointer.
            Base.unsafe_convert(::Type{Ptr{Cvoid}}, obj::$cls_nm) = obj.handle
            Base.unsafe_convert(::Type{Ptr{$cls_nm}}, obj::$cls_nm) = Ptr{$cls_nm}(obj.handle)

            """)

            push!(exports, cls_nm)
        end
        if !isempty(early_types)
            idiomatic_early_slot > 0 ||
                Base.error("a record names a factory class, but the struct section has no slot for its type")
            struct_chunks[idiomatic_early_slot] = """
            # =============================================================================
            # Idiomatic Class Types (ahead of the records whose fields name them)
            # =============================================================================

            """ * join(early_types)
        end
    end

    # =============================================================================
    # METHOD PROXIES  (Julian dispatch on idiomatic structs)
    # =============================================================================
    # For each instance method of an idiomatic class, emit a Julian wrapper:
    #   method_name(obj::ClassName, other_args...) = GC.@preserve obj ClassName_method_name(obj.handle, ...)
    # This gives multi-dispatch semantics: the same method name works for multiple
    # classes (e.g. area(c::Circle) and area(r::Rectangle) dispatch independently).
    # Each proxy written: (its chunk, the raw function it calls, the C++
    # members behind it). A raw function whose receiver the overload
    # prediction makes strict takes the owning object, never its untyped
    # handle; the proxies are patched once the prediction has run.
    proxy_slots = Tuple{Int,String,Set{String}}[]
    # What every proxy and every function takes of Julia's real numbers (`_real_levels`):
    # a proxy is a method beside the functions of its name.
    proxy_kinds = _by_name_and_count(())
    if !isempty(idiomatic_classes)
        proxy_name(meth) = _julia_function_name(meth["name"]; rename = false,
                                                keep_underscores = _keeps_own_underscores(String(get(meth, "mangled", ""))))
        proxied_enum(t) = haskey(emitted_enum_base, String(t))
        free_kinds = _by_name_and_count(_free_real_kinds(functions, struct_types, proxied_enum))
        for cls_nm in sort(collect(keys(idiomatic_classes)))
            # (Called as the raw function is: without a count it fills, `[wrap.lengths]`.)
            methods = Any[_without_filled_count(m) for m in get(class_methods, cls_nm, Any[])]
            isempty(methods) && continue

            push!(struct_chunks, """
            # Method proxies for $cls_nm
            """)

            # One proxy per dispatch signature. Keyed by the text, parameter
            # names included, two overloads one Julia signature stands for
            # (`f(long a)`, `f(long long b)` on LP64; `f(Foo*)`, `f(Bar*)`,
            # both `::Any` here) were one method defined twice. Proxies of one
            # signature calling one raw wrapper are one proxy (the raw wrapper
            # dispatches); calling different ones (a `[wrap.rename]` of one
            # overload) is no proxy at all, named, never a pick.
            proxies = Tuple{String,String,String,String}[]   # (key, raw_jl, text, proxy_nm)
            proxy_symbols = Dict{String,Set{String}}()          # key => the C++ members behind it
            seen_proxy_sigs = Set{String}()
            class_kinds = _proxy_real_kinds(methods, proxy_name, proxied_enum)
            _by_name_and_count(class_kinds, proxy_kinds)
            class_kinds = _by_name_and_count(class_kinds)

            for meth in methods
                meth_name = meth["name"]

                # The raw Julia wrapper for ClassName::method is named ClassName_method
                raw_jl = _sanitize_julia_fn("$(cls_nm)_$(meth_name)",
                                            String(get(meth, "mangled", "")))

                # Proxy method name: just the method name part (multi-dispatch via
                # Julia types). Not a binding of the symbol, so no rename applies.
                # Its underscores are kept where the raw wrapper's are
                # (`_function_name_plan`): `flush` and `flush_` stay two proxies.
                proxy_nm = proxy_name(meth)

                # Build parameter list, skipping the implicit 'this' pointer
                meth_params = get(meth, "parameters", Any[])
                sig_parts   = String[]
                call_args   = String["obj.handle"]  # pass the raw C pointer, not the Julia wrapper
                used_names  = Set{String}()
                n_args = 1 + count(p -> lowercase(String(get(p, "name", ""))) != "this", meth_params)
                real_at = _real_levels(vcat((get(of, (proxy_nm, n_args), Vector{Symbol}[]) for of in (class_kinds, free_kinds))...))

                for (i, p) in enumerate(meth_params)
                    p_nm_raw = get(p, "name", "arg$(i)")
                    lowercase(p_nm_raw) == "this" && continue
                    # `obj` is the proxy's own receiver, and its body calls
                    # the raw function by name.
                    p_nm = _argument_name(make_cpp_identifier(p_nm_raw), i; avoid = ("obj", raw_jl))
                    while p_nm in used_names; p_nm = "$(p_nm)_$(i)"; end
                    push!(used_names, p_nm)
                    p_jt = get(p, "julia_type", "Any")
                    # Accept Any for pointer params so idiomatic wrappers pass transparently.
                    # A reference to a pointer too: the raw wrapper's own type
                    # (`Ref{Ptr{X}}`) is what refuses anything else.
                    dispatch_t = (startswith(p_jt, "Ptr{") || _is_pointer_reference(String(get(p, "c_type", "")))) ?
                                 "Any" : p_jt
                    # A `double` or `float` takes any real number no method beside this one takes.
                    level = _real_kind(dispatch_t) in (:Float32, :Float64) ? real_at[length(sig_parts)+2] : nothing
                    push!(sig_parts, "$p_nm::$(_real_param_spelling(dispatch_t, level))")
                    push!(call_args, level === nothing ? p_nm : _integer_arg_conversion(p_jt, p_nm))
                end

                other_sig    = join(sig_parts, ", ")
                call_sig_str = join(call_args, ", ")

                # Deduplicate (same method may appear twice due to DWARF duplicate
                # entries), by dispatch signature (`_concrete_sig_type`).
                proxy_key = "$(proxy_nm)($(cls_nm)," *
                    join((_concrete_sig_type(String(last(split(s, "::"; limit = 2)))) for s in sig_parts), ",") * ")"

                full_sig = isempty(other_sig) ? "obj::$cls_nm" : "obj::$cls_nm, $other_sig"

                # `obj` is dead once its handle is read, and the raw wrapper
                # allocates before the call reaches C++ (a Tier 2 invoke packs
                # its slots), so a collection there ran `obj`'s finalizer, the
                # deleting destructor, on the object the call was about to use
                # (`area(Rect(2, 3))`: a segfault in the thunk, 2026-11-10).
                # The proxy keeps the owner alive across the call.
                push!(proxies, (proxy_key, raw_jl, """
                $proxy_nm($full_sig) = GC.@preserve obj $raw_jl($call_sig_str)
                """, proxy_nm))
                push!(get!(() -> Set{String}(), proxy_symbols, proxy_key), String(get(meth, "mangled", "")))
            end

            targets = Dict{String,Set{String}}()
            for (k, raw, _, _) in proxies
                push!(get!(targets, k, Set{String}()), raw)
            end
            split_keys = sort!([k for (k, t) in targets if length(t) > 1])
            isempty(split_keys) ||
                println("  wrap: no method proxy of $cls_nm for $(length(split_keys)) signature(s) its overloads ",
                        "share under different Julia names (call those directly): ",
                        join(("$k → " * join(sort!(collect(targets[k])), ", ") for k in split_keys), "; "))
            for (k, raw, text, proxy_nm) in proxies
                (k in seen_proxy_sigs || length(targets[k]) > 1) && continue
                push!(seen_proxy_sigs, k)
                push!(struct_chunks, text)
                push!(proxy_slots, (length(struct_chunks), raw, proxy_symbols[k]))
                push!(exports, proxy_nm)
            end

            push!(struct_chunks, "\n")
        end
    end



    # Classes of this library an earlier library of the graph reached by
    # declaration alone (`_earlier_placeholders`): its owning types convert to
    # that library's placeholder pointer type.
    let ph = get(metadata, "earlier_placeholders", Dict{String,Any}())
        if !isempty(ph)
            handle_types = Dict{String,Vector{String}}()
            for (k, _) in ph
                hts = String[]
                jn = _sanitize_cpp_type_name(String(k))
                haskey(idiomatic_classes, jn) && push!(hts, jn)
                (haskey(deleters, String(k)) && !haskey(idiomatic_classes, jn)) && push!(hts, "Managed" * jn)
                isempty(hts) || (handle_types[String(k)] = hts)
            end
            chunk = _placeholder_conversions_chunk(ph, handle_types)
            isempty(chunk) || push!(struct_chunks, chunk)
        end
    end

    # Track exported function names
    # exports already initialized at top

    # Dead-thunk elimination: collect mangled names of functions that actually
    # need MLIR thunks (Tier 2 dispatch). Written as thunk_manifest.json so
    # JITManager can skip generating thunks for Tier 3 (ccall) functions.
    needed_function_thunks = Set{String}()

    # Constant name => the mangled symbol that owns it, for the AOT thunk-address
    # slots. Keyed on `mangled` for the same reason `_slice_const_name!` is:
    # `julia_name` is not injective over it, and two functions sharing one slot
    # would each call whichever thunk `__init__` resolved last.
    aot_fptr_taken = Dict{String,String}()

    # Records whose Julia type puts bytes where C has a float or double: the
    # byte blobs, and field-emitted ones (see the dispatch decision).
    _blob_names = @isdefined(blob_struct_names) ? union(blob_struct_names, sse_bytes_struct_names) :
                  Set{String}()
    # The padding the structs of fields above hold as bytes, read off their
    # text (`emitted_pad_ranges`), for the gate's padding question
    # (`_plain_call_refusal`): the name a record is emitted under is the one
    # `_crosses_small_blob` asks for.
    _pad_ranges = emitted_pad_ranges(join(struct_chunks), dwarf_structs,
        key -> replace(replace(replace(_sanitize_cpp_type_name(String(key)), "*" => "Ptr"), "&" => "Ref"),
                       r"[^a-zA-Z0-9_]" => "_");
        skip = _blob_names,
        member_keys = blob_member_keys)

    # A parameter's `ccall` type, from its metadata julia_type. The parameter
    # loop below spells each parameter so, and a callback's `@cfunction`
    # example spells the types of its signature so (`_callback_param_type`).
    function _ccall_param_type(julia_type::AbstractString, c_type_name::AbstractString)::String
        # A reference or pointer to a type Julia cannot hold (`long double&`,
        # `unsigned __int128&`) arrives as `Ref{Any}`/`Ptr{Any}` and is the
        # address of a caller's buffer (`_pointee_safe_type`; Boost.Charconv's
        # `long double` from_chars, 33 signatures in that wrapper, 2026-11-01).
        julia_type = _pointee_safe_type(julia_type)
        # A reference to a pointer is the address of a pointer, also where the
        # metadata (built before the build typed it so) says `Ref{X}`.
        julia_type = _reference_to_pointer_type(julia_type, c_type_name)
        # A `char` by value is the host's `char` (`_char_param_ctype`).
        julia_type = _char_param_ctype(julia_type, c_type_name)
        # A reference or pointer to a pointer: the pointer inside is spelled as
        # a pointer parameter is, and the outer level kept. Sanitized whole,
        # `Ref{Ptr{ns::Outer::X}}` named `Ptr_ns_Outer_X`, which nothing
        # defines, and the module did not load.
        let nm = match(r"^(Ref|Ptr)\{((?:Ref|Ptr)\{.*\})\}$", julia_type)
            if nm !== nothing
                inner = String(nm.captures[2])
                leaf = _innermost_pointee(inner)
                if occursin(r"::|[^A-Za-z0-9_{},\[\] ]", inner) ||
                   _record_name_as_emitted(leaf, emitted_record_names) != leaf
                    return "$(nm.captures[1]){$(_ccall_param_type(inner, ""))}"
                end
            end
        end
        # Replace blocklisted internal types (e.g. _IO_FILE) with Cvoid
        let bm = match(r"^(Ref|Ptr)\{(.*)\}$", julia_type)
            if bm !== nothing && String(bm.captures[2]) in _INTERNAL_TYPE_BLOCKLIST
                julia_type = "Ptr{Cvoid}"
            end
        end

        # Sanitize C++ template types in parameter julia_type (e.g. "Ref{allocator<int> >}")
        if occursin(r"[<>]", julia_type)
            m = match(r"^(Ref|Ptr)\{(.*)\}$", julia_type)
            if m !== nothing
                wrapper_kw, inner = m.captures
                # If inner type is an STL-internal (allocator<>, char_traits<>, etc.),
                # fall back to Ptr{Cvoid} — the type is opaque and not user-accessible.
                if _stl_internal(String(inner))
                    julia_type = "Ptr{Cvoid}"
                else
                    inner_safe = _sanitize_cpp_type_name(inner)
                    julia_type = "$wrapper_kw{$inner_safe}"
                end
            else
                julia_type = _sanitize_cpp_type_name(julia_type)
            end
        end
        # Also sanitize namespace separators (::) and other non-identifier chars
        # that can appear in Ptr{namespace::type} style references from DWARF
        # Allow spaces (e.g. "NTuple{4, UInt8}") to pass through unsanitized
        if occursin(r"::|[^A-Za-z0-9_{},\[\] ]", julia_type) && julia_type != "Any"
            m = match(r"^(Ref|Ptr)\{(.*)\}$", julia_type)
            if m !== nothing
                wrapper_kw, inner = m.captures
                inner_safe = _sanitize_cpp_type_name(inner)
                julia_type = isempty(inner_safe) ? "Ptr{Cvoid}" : "$wrapper_kw{$inner_safe}"
            else
                julia_type = _sanitize_cpp_type_name(julia_type)
            end
        end
        julia_type = _record_name_as_emitted(julia_type, emitted_record_names)

        # Determine the actual C type for ccall
        # If julia_type is "Any" but c_type has a name, it's likely a struct
        return if julia_type == "Any" && !isempty(c_type_name) && c_type_name in struct_types
            String(c_type_name)  # Use the struct name directly
        else
            julia_type
        end
    end
    _callback_type = _callback_param_type(_ccall_param_type, dwarf_structs)
    # The type names the module binds, read off the text once, and only for a
    # library that has a callback to document.
    _callback_names = Ref{Union{Nothing,Set{String}}}(nothing)
    function _callback_type_names()
        _callback_names[] === nothing && (_callback_names[] =
            union(_defined_type_names(join(struct_chunks)), _pending_enum_type_names(enum_chunks), imported_jl_names))
        return _callback_names[]
    end
    # What a callback passes by value that `@cfunction` would misplace
    # (`_CallbackTypes`): what a plain call crossing the same type is refused
    # for. A function goes to its thunk then, and a callback has none.
    function _callback_misplaced(ret, params)::Vector{String}
        void = Dict{String,Any}("name" => "", "c_type" => "void", "julia_type" => "Cvoid")
        out = String[]
        for (e, is_ret) in Iterators.flatten((((ret, true),), ((p, false) for p in params)))
            t = String(e["julia_type"])
            fine = if t in _callback_type_names()
                func = Dict{String,Any}("name" => "callback", "mangled" => "callback", "is_noexcept" => true,
                                        "parameters" => is_ret ? Any[] : Any[e], "return_type" => is_ret ? e : void)
                !haskey(idiomatic_classes, t) &&
                    is_ccall_safe(func, dwarf_structs; record_abi, pad_ranges = _pad_ranges) &&
                    !_crosses_small_blob(func, dwarf_structs, record_abi, _blob_names)
            else                                            # a scalar or an address
                _plain_call_refusal(e, dwarf_structs, record_abi; ret = is_ret, pad_ranges = _pad_ranges) === nothing
            end
            fine || push!(out, "$(is_ret ? "returns" : "takes") `$t` by value")
        end
        return out
    end
    _callback_types = _CallbackTypes(_callback_type, _callback_type_names, _callback_misplaced)

    # Overloads that differ only in an integer parameter's width. An integer
    # parameter is annotated `::Integer` so a caller can pass any Julia
    # integer, which makes `f(int)` and `f(long long)` one Julia signature; the
    # dedup then keeps the last definition and the other C++ entry point is
    # unreachable (Boost.Charconv's integer `to_chars` kept only the `unsigned
    # long long` one, 2026-10-31). Where two or more functions would share a
    # name and a signature, the parameters whose C integer type differs
    # between them keep that type (`value::Cint`, `value::Clonglong`), so
    # dispatch tells them apart; the parameters the group agrees on stay
    # `::Integer`. Positions index `func["parameters"]`, before any `this`.
    # The same for a pointer's target and for an enum beside a pointer: those
    # positions take `_strict_param_spelling`, with the names this module
    # emits, the owning types that convert to each record's pointer, and the
    # enums it emitted, which the loop below spells the same way.
    _sig_type_bound(t) = _type_name_bound(t, defined_struct_names)
    _sig_is_enum(t) = haskey(emitted_enum_base, String(t))
    # Ownership (`_ownership_kind`): the kinds the final text may name, by id,
    # and what holds an object in place. `Owned{T}` needs a `T` that is plain
    # bits: the bytes of a container, or a record this module emits as an
    # immutable struct. A record emitted `mutable` (a named union, a bitfield
    # record) keeps what it had.
    ownership_kinds = Dict{Int,Any}()
    mutable_struct_names = (isempty(own_types) && isempty(own_arrays) && isempty(own_fixed) && isempty(own_lists) && isempty(own_containers) && isempty(own_texts) && isempty(own_member_types)) ? Set{String}() :
        Set{String}(String(m.captures[1]) for m in
                    eachmatch(r"^[ \t]*mutable struct ([A-Za-z_][A-Za-z0-9_]*)"m, join(struct_chunks)))
    _own_kind(c; ret::Bool = false) = _ownership_kind(c, own_types, dwarf_structs, record_abi; ret)
    # A factory class's name is bound to its owning handle type, never to
    # the bytes of an object.
    _value_struct(jt) = jt in defined_struct_names && !(jt in mutable_struct_names) &&
                        !(jt in placeholder_struct_names) && !haskey(idiomatic_classes, jt)
    # The Julia type that holds an object of `kind` in place where a return
    # is typed `jt`, or `nothing`: a container's bytes at the COMPILER's
    # size (the table a wrapper sizes one from when the DWARF has no fact
    # must never decide how much storage C++ builds into), or the record's
    # own struct.
    _holder_type(jt, kind) = (kind.align > 16 || kind.size <= 0) ? nothing :
        occursin(r"^NTuple\{\d+, UInt8\}$", jt) ? "NTuple{$(kind.size), UInt8}" :
        (_value_struct(jt) && _sanitize_cpp_type_name(kind.key) == jt) ? String(jt) : nothing
    _holds_in_place(jt, kind) = _holder_type(jt, kind) !== nothing
    # A library class taken by value that a return hands back as the object
    # itself: the position takes the plain value, the object, or `move` of it.
    _owned_value(ct, c) = begin
        isempty(own_types) && return false
        FG = JLCSIRGenerator.FunctionGen
        (FG._stl_by_value(String(c)) || FG.takes_object_address(String(c), dwarf_structs, record_abi)) && return false
        k = _own_kind(c)
        k !== nothing && k.ends && _value_struct(String(ct)) && _holds_in_place(String(ct), k)
    end
    # A reference to a smart pointer the wrapper returns as the object itself.
    _owned_ref(c) = begin
        isempty(own_types) && return false
        FG = JLCSIRGenerator.FunctionGen
        t = FG._strip_top_cv(String(strip(String(c))))
        t = endswith(t, "&&") ? chop(t; tail = 2) : endswith(t, "&") ? chop(t) : return false
        k = _own_kind(FG._strip_top_cv(String(t)); ret = true)
        k !== nothing && k.ends && k.align <= 16
    end
    owned_struct_names = Set{String}()
    for key in sort!(collect(keys(own_types)))
        facts = own_types[key]
        (facts isa AbstractDict && get(facts, "ends", false) == true) || continue
        jn = _sanitize_cpp_type_name(String(key))
        _value_struct(jn) && push!(owned_struct_names, jn)
    end
    # A reference to a class made with `new`: its owning type passes there too.
    heap_owned_set = Set{String}(heap_owned)
    # ...and so does the owning type of a class Julia can implement.
    foreach(k -> push!(heap_owned_set, _sanitize_cpp_type_name(k)), keys(override_classes))
    # ...and so does the owning type of a class another library of the graph
    # owns, where that wrapper gave it the conversion (`_imported_owners`).
    imported_owners = _imported_owners(dwarf_structs, _sanitize_cpp_type_name)
    _managed_ref(ct) = begin
        (isempty(heap_owned_set) && isempty(imported_owners)) && return nothing
        m = match(r"^Ref\{([A-Za-z_][A-Za-z0-9_]*)\}$", String(ct))
        own = m === nothing ? nothing : get(imported_owners, String(m.captures[1]), nothing)
        own === nothing || return own.by_ref ? own.spelled : nothing
        (m !== nothing && String(m.captures[1]) in heap_owned_set) ? "Managed" * String(m.captures[1]) : nothing
    end
    # A reference to a class a return hands back as the object itself.
    _owned_class_ref(ct) = begin
        isempty(owned_struct_names) && return false
        m = match(r"^Ref\{([A-Za-z_][A-Za-z0-9_]*)\}$", String(ct))
        m !== nothing && String(m.captures[1]) in owned_struct_names
    end
    _sig_owners(t) = begin
        jn = String(t)
        out = String[]
        haskey(idiomatic_classes, jn) && push!(out, jn)
        any(k -> _sanitize_cpp_type_name(k) == jn && !haskey(idiomatic_classes, jn), keys(deleters)) &&
            push!(out, "Managed" * jn)
        # The owning type of a class Julia can implement, beside the factory
        # struct or where the library has nothing that deletes one.
        jn in heap_owned_set && !("Managed" * jn in out) && push!(out, "Managed" * jn)
        # A class another library of the graph owns: its owning type there.
        if haskey(imported_owners, jn)
            o = imported_owners[jn]
            o.factory && push!(out, jn)
            o.spelled == jn || push!(out, o.spelled)
        end
        # A class a by-value return hands back as the object itself passes
        # where its pointer or reference is taken.
        jn in owned_struct_names && push!(out, "$(_OWNED){$jn}")
        out
    end
    # The emitted classes that begin with a class (`_primary_bases`): their
    # objects are one of it at the same address. A member's receiver made
    # strict takes them too (`_receiver_collision_groups`). Asked only there,
    # so built on first use.
    _derived_index = Ref{Union{Nothing,Dict{String,Vector{String}}}}(nothing)
    _sig_derived(t) = begin
        if _derived_index[] === nothing
            idx = Dict{String,Vector{String}}()
            for key in sort!(collect(keys(dwarf_structs)))
                jn = _sanitize_cpp_type_name(key)
                jn in defined_struct_names || continue
                for b in _primary_bases(key)
                    (b != jn && b in defined_struct_names) && push!(get!(() -> String[], idx, b), jn)
                end
            end
            foreach(v -> unique!(sort!(v)), values(idx))
            _derived_index[] = idx
        end
        get(_derived_index[], String(t), String[])
    end
    # The emitted classes deriving from each emitted class, at any depth, with
    # where its part is in their objects (`_ancestor_offsets`): an offset, or
    # `(:virtual | :ambiguous, upcast helper)`. A reference to a class that has
    # any takes their objects (`JITManager.ClassRef`), and the wrapper writes
    # the offsets its text needs (`_base_offset_chunk`). Only this module's own
    # derived classes: an imported one's are its owner's.
    _ref_index = Ref{Union{Nothing,Dict{String,Vector{Tuple{String,Any}}}}}(nothing)
    _ref_derived_all(t) = begin
        if _ref_index[] === nothing
            helpers = Set{String}(first.(upcast_pairs))
            idx = Dict{String,Vector{Tuple{String,Any}}}()
            seen = Set{String}()
            bases_of(k) = begin
                out = Tuple{String,Bool,Int}[]
                for base in get(get(dwarf_structs, k, Dict{String,Any}()), "base_classes", Any[])
                    base isa AbstractDict || continue
                    b = _base_struct_key(base, k)
                    b === nothing && continue
                    o = get(base, "offset", 0)
                    push!(out, (b, get(base, "virtual", false) == true, o isa Integer ? Int(o) : 0))
                end
                out
            end
            for key in sort!(collect(keys(dwarf_structs)))
                _imported(key) && continue
                jn = _sanitize_cpp_type_name(key)
                (jn in defined_struct_names && !(jn in seen)) || continue
                push!(seen, jn)
                for (bkey, at) in _ancestor_offsets(key, bases_of)
                    bjn = _sanitize_cpp_type_name(bkey)
                    (bjn != jn && bjn in defined_struct_names) || continue
                    if !(at isa Integer)
                        h = replace(jn, r"[^a-zA-Z0-9_]" => "_") * "_as_" * replace(bjn, r"[^a-zA-Z0-9_]" => "_")
                        at = (at, h in helpers ? h : "")
                    end
                    push!(get!(() -> Tuple{String,Any}[], idx, bjn), (jn, at))
                end
            end
            foreach(v -> sort!(v; by = first), values(idx))
            _ref_index[] = idx
        end
        get(_ref_index[], String(t), Tuple{String,Any}[])
    end
    _sig_ref_derived(t) = String[d for (d, at) in _ref_derived_all(t) if at isa Integer]
    # Every class of this module as `_class_table_chunk` writes it, read once
    # the structs' text is final. An imported class is its owner's to list.
    _classes_of(text) = begin
        emitted = setdiff(Set{String}(_defined_type_names(text)), imported_jl_names)
        helpers = Set{String}(first.(upcast_pairs))
        spelled(base) = replace(String(get(base, "type", "")), r"^(class|struct)\s+" => "")
        scoped(n, sc) = sc isa AbstractString && !isempty(sc) && !startswith(n, sc * "::") ? "$(sc)::$(n)" : String(n)
        entries_of(k) = Any[b for b in get(get(dwarf_structs, k, Dict{String,Any}()), "base_classes", Any[]) if b isa AbstractDict]
        offset(b) = (o = get(b, "offset", 0); o isa Integer ? Int(o) : 0)
        named(k) = Tuple{String,Bool,Int}[(b, get(e, "virtual", false) == true, offset(e))
                                          for e in entries_of(k) for b in (_base_struct_key(e, k),) if b !== nothing]
        out = Tuple{String,String,Vector{Tuple{String,Any,String}},Vector{Tuple{String,Any}},Bool}[]
        seen = Set{String}()
        for key in sort!(collect(keys(dwarf_structs)))
            info = dwarf_structs[key]
            (info isa AbstractDict && !_imported(key) && !startswith(key, "__enum__")) || continue
            occursin(r"lambda|unnamed|anonymous", key) && continue
            jn = _sanitize_cpp_type_name(key)
            (jn in emitted && !(jn in seen)) || continue
            push!(seen, jn)
            bases = Tuple{String,Any,String}[]
            unnamed = Tuple{String,Any}[]
            above = _ancestor_offsets(key, named)
            for b in sort!(collect(keys(above)))
                bjn = _sanitize_cpp_type_name(b)
                if bjn in emitted || bjn in imported_jl_names
                    h = replace(jn, r"[^a-zA-Z0-9_]" => "_") * "_as_" * replace(bjn, r"[^a-zA-Z0-9_]" => "_")
                    bjn == jn || push!(bases, (bjn, above[b], above[b] isa Integer || !(h in helpers) ? "" : h))
                else
                    push!(unnamed, (scoped(b, get(dwarf_structs[b], "scope", nothing)), above[b]))
                end
            end
            for (k, at) in vcat(Tuple{String,Any}[(key, 0)], Tuple{String,Any}[(b, above[b]) for b in sort!(collect(keys(above)))])
                for e in entries_of(k)
                    _base_struct_key(e, k) === nothing || continue
                    where_ = at isa Integer && get(e, "virtual", false) != true ? at + offset(e) :
                             at isa Integer ? :virtual : at
                    b = (scoped(spelled(e), get(e, "scope", nothing)), where_)
                    b in unnamed || push!(unnamed, b)
                end
            end
            # A system struct is listed as one only declared, as it was when the
            # wrapper had only its name: its position takes what it took.
            push!(out, (jn, scoped(key, get(info, "scope", nothing)), bases, unnamed,
                        get(info, "conflict", false) != true && !_is_pointee(info)))
        end
        for jn in sort!(collect(placeholder_struct_names))
            (jn in emitted && !(jn in seen)) || continue
            n = get(placeholder_cxx_names, jn, "")
            (isempty(n) || occursin(r"lambda|unnamed|anonymous", n)) && continue
            push!(out, (jn, n, Tuple{String,Any,String}[], Tuple{String,Any}[], false))
        end
        return out
    end
    # A reference to a class others derive from, where no sibling overload
    # takes a pointer to one of them at the position (`_class_ref_overlaps`,
    # filled once the functions the loop emits are known).
    _class_ref(c, ct) = (n = _class_ref_name(c, ct);
                         (n !== nothing && n in defined_struct_names && !isempty(_ref_derived_all(n))) ? n : nothing)
    class_ref_overlaps = Ref(Dict{String,Set{Int}}())
    _class_ref_at(mangled, raw_i, c, ct) =
        raw_i in get(class_ref_overlaps[], String(mangled), _NO_POSITIONS) ? nothing : _class_ref(c, ct)
    # A `std::function` parameter a Julia function is taken for: by value, by
    # `const&` or by `&&`, of a type whose call the build described and the
    # wrapper carries (`_std_function_plan`). A non-`const` reference is an
    # object the function may write to, and a pointer names one: both keep
    # what they took. `function_plans` is every such type by kind id, for the
    # section that defines what the call sites name (`_std_function_chunk`);
    # `function_refusals` the types described and not carried, with why.
    function_plans = Dict{Int,Any}()
    function_refusals = Dict{String,String}()
    _function_types = String[]
    for f in functions, c in Iterators.flatten(((String(get(get(f, "return_type", Dict()), "c_type", "")),),
                                                (String(get(q, "c_type", "")) for q in get(f, "parameters", Any[]))))
        JLCSIRGenerator.FunctionGen.std_function_key(c) === nothing || push!(_function_types, c)
    end
    for c in sort!(unique(_function_types))
        fp = _std_function_plan(c, own_types, dwarf_structs, record_abi)
        fp isa NamedTuple && (function_plans[fp.kind.id] = fp)
        fp isa String && (function_refusals[_std_function_facts(c, own_types, dwarf_structs, record_abi)[1]] = fp)
    end
    # The pointer a reference position is checked against: the placeholder's
    # typed pointer where the module has one.
    _function_pointer_type(fp) = (jn = _sanitize_cpp_type_name(fp.key);
        jn in placeholder_struct_names ? "Ptr{$jn}" : _declared_pointer(String(fp.key)))
    _function_param(c) = begin
        isempty(function_plans) && return nothing
        FG = JLCSIRGenerator.FunctionGen
        FG.std_function_key(String(c)) === nothing && return nothing
        FG.std_function_position(String(c)) in (:value, :const_ref, :rvalue_ref) || return nothing
        fp = _std_function_plan(String(c), own_types, dwarf_structs, record_abi)
        fp isa NamedTuple ? fp : nothing
    end
    # An array (a `std::vector`) the build's compiler described: what a
    # wrapper does with it, once per type (`_array_plan`). `array_plans` is
    # every carried type by kind id, for the constants the call sites name
    # (`_array_shape_chunk`); `array_refusals` the types described and not
    # carried, with why.
    array_plans = Dict{Int,Any}()
    array_refusals = Dict{String,String}()
    array_plan_of = Dict{String,Any}()
    _enum_name(t, n) = _enum_julia_name(t, n, dwarf_structs, j -> get(emitted_enum_base, j, nothing))
    # ...and any other container (`_container_plan`): a plan with the fields the
    # code below reads of an array's, `container` marking it as one.
    containers = _ContainerContext(own_containers, own_parts, own_types, own_skipped, dwarf_structs, _value_struct, _enum_name,
                                   array_plans, Dict{Int,Any}(), _sig_owners)
    container_refusals = Dict{String,String}()
    container_returns = Dict{String,String}()
    _array_of(c) = begin
        (isempty(own_arrays) && isempty(own_containers)) && return nothing
        FG = JLCSIRGenerator.FunctionGen
        key = something(FG.array_key(String(c)), FG.container_key(String(c), record_abi), Some(nothing))
        key === nothing && return nothing
        get!(array_plan_of, key) do
            ap = _array_plan(String(c), own_arrays, dwarf_structs; value_struct = _value_struct, enum_name = _enum_name, given = true)
            ap isa NamedTuple && (array_plans[ap.kind.id] = ap)
            ap isa String && (array_refusals[key] = ap)
            ap === nothing || return ap
            cp = _container_plan(key, containers)
            cp isa String && (container_refusals[key] = cp)
            cp
        end
    end
    # ...as a return is read into: not one whose plan is for what a function is given.
    _array_read(c) = (ap = _array_of(c); ap isa NamedTuple && !_is_container(ap) && ap.given_only ? nothing : ap)
    # ...and, for a pointer a function returns, one that is read in place alone
    # (`_in_place_plan`).
    _visited_of(c) = begin
        ap = _array_read(c)
        ap isa String || return ap
        key = something(JLCSIRGenerator.FunctionGen.array_key(String(c)), JLCSIRGenerator.FunctionGen.container_key(String(c), record_abi))
        return _in_place_plan(key, containers)
    end
    # How a call takes a container's C type, and the struct it takes one as.
    _container_how_passed(c, ap) = _container_passing(String(c), ap.kind, dwarf_structs, record_abi;
                                                      class_raii, value_struct = _value_struct)
    # A parameter by value, by `const&` or by `&&` whose array can be built
    # from elements (`_array_reads`), and one by a reference that is not
    # `const`, which the function writes and the wrapper reads back
    # (`_array_writes`).
    _array_at(c, positions) = begin
        ap = _array_of(c)
        (ap isa NamedTuple && ap.builds &&
         JLCSIRGenerator.FunctionGen.array_position(String(c)) in positions &&
         (!_is_container(ap) || _container_how_passed(c, ap) !== nothing)) ? ap : nothing
    end
    _array_reads(c) = _array_at(c, (:value, :const_ref, :rvalue_ref))
    _array_writes(c) = _array_at(c, (:ref,))
    # A fixed array (a `std::array`) the build's compiler described: what a
    # wrapper does with it, once per type (`_fixed_type_plan`), and at which
    # positions: by value, by `const&`, by `&&`, and by a reference the
    # function writes (`_fixed_at`).
    fixed_plans = Dict{String,Any}()
    fixed_refusals = Dict{String,String}()
    _fixed_of(c) = begin
        isempty(own_fixed) && return nothing
        key = JLCSIRGenerator.FunctionGen.fixed_array_key(String(c))
        key === nothing && return nothing
        get!(fixed_plans, key) do
            xp = _fixed_type_plan(key, own_fixed, dwarf_structs; value_struct = _value_struct)
            xp isa String && (fixed_refusals[key] = xp)
            xp
        end
    end
    _fixed_at(c) = begin
        xp = _fixed_of(c)
        (xp isa NamedTuple &&
         JLCSIRGenerator.FunctionGen.array_position(String(c)) in (:value, :const_ref, :rvalue_ref, :ref)) ? xp : nothing
    end
    # A list of initial values (a `std::initializer_list`) a function takes: how
    # a Julia vector or tuple becomes one (`_list_plan`). `list_plans` is
    # every carried type by row id, for the constants the call sites name
    # (`_list_chunk`); `list_refusals` the types not carried, with why.
    list_plans = Dict{Int,Any}()
    list_refusals = Dict{String,String}()
    list_plan_of = Dict{Tuple{String,String},Any}()
    _list_of(c, ct) = get!(list_plan_of, (String(c), String(ct))) do
        lp = _list_plan(String(c), String(ct), own_lists, own_types, dwarf_structs; own_elements, own_skipped,
                        value_struct = _value_struct, bound = _sig_type_bound, owners = _sig_owners, containers)
        lp isa NamedTuple && (list_plans[lp.id] = lp)
        lp isa String && (list_refusals[JLCSIRGenerator.FunctionGen.list_key(String(c))] = lp)
        lp isa NamedTuple ? lp : nothing
    end
    # A view of elements (a `std::span`, a library's own) a function takes by value, by
    # `const&` or by `&&`, or returns by value: what a wrapper does with it, once per type
    # (`_elem_view_plan`). By value the call passes the module's struct of it.
    elem_view_plans = Dict{Int,Any}()
    elem_view_refusals = Dict{String,String}()
    elem_view_plan_of = Dict{String,Any}()
    _elem_view_of(c, ct, positions) = begin
        isempty(own_elem_views) && return nothing
        FG = JLCSIRGenerator.FunctionGen
        (FG.array_position(String(c)) in positions) || return nothing
        key = FG.element_view_key(String(c), dwarf_structs, record_abi)
        key === nothing && return nothing
        vp = get!(elem_view_plan_of, key) do
            p = _elem_view_plan(key, get(own_elem_views, key, nothing), dwarf_structs; value_struct = _value_struct,
                                enum_name = _enum_name, given = true)
            p isa NamedTuple && (elem_view_plans[p.kind.id] = p)
            p isa String && (elem_view_refusals[key] = p)
            p
        end
        vp isa NamedTuple || return nothing
        (FG.array_position(String(c)) !== :value || _elem_view_struct(vp, String(ct), dwarf_structs, _value_struct)) ? vp : nothing
    end
    _elem_view_taken(c, ct) = (vp = _elem_view_of(c, ct, (:value, :const_ref, :rvalue_ref));
                               vp !== nothing && vp.builds ? vp : nothing)
    _elem_view_returned(c, ct) = (vp = _elem_view_of(c, ct, (:value,)); vp !== nothing && !vp.given_only ? vp : nothing)
    # Text beside `std::string` the build's compiler described: what a wrapper does
    # with it, once per type (`_text_type_plan`), and where a function returns one.
    text_plans = Dict{String,Any}()
    text_refusals = Dict{String,String}()
    _text_of(c) = begin
        isempty(own_texts) && return nothing
        key = JLCSIRGenerator.FunctionGen.text_key(String(c), dwarf_structs, record_abi)
        key === nothing && return nothing
        tp = get!(text_plans, key) do
            p = _text_type_plan(key, get(own_texts, key, nothing), dwarf_structs, record_abi; value_struct = _value_struct)
            p isa String && (text_refusals[key] = p)
            p
        end
        return tp isa NamedTuple ? tp : nothing
    end
    # (One of the standard library's that owns its characters: no function reads the
    # object it was. A class of the library's keeps coming back as itself.)
    _text_returned(c) = (tp = _text_of(c);
                         tp !== nothing && tp.std && !tp.view &&
                         JLCSIRGenerator.FunctionGen.array_position(String(c)) in (:value, :const_ref) ? tp : nothing)
    # A view of characters a function returns, read into a `String`
    # (`_text_view_return_plan`).
    _text_view_returned(c, ct) = _text_view_return_plan(String(c), String(ct), dwarf_structs, record_abi; own_views,
                                                        value_struct = _value_struct)
    # An overload that reads an array beside its twin that writes it: one
    # Julia signature, and the twin that writes is the one a Julia vector
    # reaches (`_array_const_shadowed`).
    array_const_shadowed = isempty(own_arrays) && isempty(own_containers) ? Set{String}() :
        _array_const_shadowed(functions, c -> _array_writes(c) !== nothing, c -> _array_reads(c) !== nothing)
    isempty(array_const_shadowed) ||
        println("  wrap: $(length(array_const_shadowed)) function(s) that read a std::vector$(isempty(own_containers) ? "" : " or another container") are not wrapped beside the ",
                "overload that takes it by a reference that is not const: a Julia vector goes to that one, as C++ ",
                "gives it a vector that is not const, and its result is written back")
    # An rvalue-reference overload beside its lvalue twin is not emitted at
    # all (`_rvalue_shadowed`), so it takes no part in the prediction either.
    rvalue_shadowed = _rvalue_shadowed(functions)
    # ...and neither is a member declared `&&` beside the one for an object
    # that is no temporary (`_rvalue_member_shadowed`).
    union!(rvalue_shadowed, _rvalue_member_shadowed(functions))
    # A `const` member beside its twin that is not `const`: one Julia
    # signature, and the twin is the one C++ calls on an object that is not
    # `const`, which is every object a Julia caller holds (`_const_shadowed`).
    # The `const` one stays where it hands Julia a value and the twin does
    # not hand one of that kind (a scalar, an enum, text, a vector or a tuple
    # beside a record or an address; a record beside an address), and where
    # the wrapper refuses the twin and not it.
    _reads_value(c) = _string_ref_return_plan(String(c), record_abi) !== nothing || _text_returned(c) !== nothing ||
        (!isempty(own_elem_views) && JLCSIRGenerator.FunctionGen.array_position(String(c)) == :value &&
         _elem_view_returned(c, _sanitize_cpp_type_name(JLCSIRGenerator.FunctionGen._strip_top_cv(String(c)))) !== nothing) ||
        (!isempty(own_views) &&
         _text_view_returned(c, _sanitize_cpp_type_name(JLCSIRGenerator.FunctionGen._strip_top_cv(String(c)))) isa NamedTuple) ||
        (JLCSIRGenerator.FunctionGen.array_position(String(c)) == :value &&
         _string_return_plan(String(c), record_abi; own_types) isa Tuple) ||
        (ap = _array_read(c);
         ap isa NamedTuple && JLCSIRGenerator.FunctionGen.array_position(String(c)) in (:value, :const_ref)) ||
        (JLCSIRGenerator.FunctionGen.array_position(String(c)) in (:value, :const_ref) &&
         (key = JLCSIRGenerator.FunctionGen.fixed_array_key(String(c));
          key !== nothing && !isempty(own_fixed) &&
          _fixed_type_plan(key, own_fixed, dwarf_structs; value_struct = _value_struct) isa NamedTuple))
    _twin_callable(f) = JLCSIRGenerator.FunctionGen.thunk_crossings(f, dwarf_structs, record_abi; class_raii).trap === nothing
    const_shadowed = _const_shadowed(functions, _reads_value;
                                     emitted = m -> !(m in rvalue_shadowed) && !(m in array_const_shadowed),
                                     callable = _twin_callable, is_enum = _sig_is_enum,
                                     structs = dwarf_structs, record_abi)
    isempty(const_shadowed) ||
        println("  wrap: $(length(const_shadowed)) const member function(s) are not wrapped beside the member of the ",
                "same name and parameters (a class by value or by const& alike) that is not const, unless only the ",
                "const one gives Julia a value: that one is what C++ calls on an object that is not ",
                "const, which is what Julia holds. A [wrap.rename] key on a const member's symbol keeps it, under ",
                "the name given")
    # The member functions with a vtable slot, by symbol: the `virtual` rows
    # the build writes for every member a library record declares
    # (`record_abi`'s `methods`). Metadata without the rows has none, and a
    # `noexcept` virtual keeps its `ccall` until a rebuild.
    virtual_symbols = Set{String}(String(get(row, "symbol", ""))
                                  for facts in values(record_abi) if facts isa AbstractDict
                                  for row in get(facts, "methods", Any[])
                                  if row isa AbstractDict && get(row, "virtual", false) == true)
    # One constructor and one destructor binding per class, the complete-object
    # variant (`_structor_bindings`): the other variant of a member is not
    # emitted, and one the library cannot back is a refusal with its declared
    # parameters, which is how the prediction sees it too.
    (structor_skipped, structor_refused) = _structor_bindings(functions, dwarf_structs)
    foreach(m -> delete!(structor_refused, m), keys(virtual_ends))    # not called
    _declared_structor(f) = !haskey(structor_refused, String(get(f, "mangled", ""))) ? f :
        merge(f, Dict{String,Any}("parameters" => _structor_parameters(
            f, startswith(String(get(f, "name", "")), "~") ? :dtor : :ctor)[1]))
    let classes = sort!(unique(String[String(get(f, "class", "")) for f in functions
                                      if haskey(structor_refused, String(get(f, "mangled", "")))]))
        isempty(classes) || println("  wrap: $(length(structor_refused)) constructor/destructor wrapper(s) of ",
                                    "$(length(classes)) class(es) are refusals (a class with a virtual base ",
                                    "whose complete-object variant the library lacks, or metadata to rebuild): ",
                                    join(first(classes, 8), ", "), length(classes) > 8 ? ", …" : "")
    end
    # ...and no constructor of an abstract class is bound at all
    # (`_abstract_constructor_refusals!`).
    let classes = _abstract_constructor_refusals!(structor_refused, functions, structor_skipped, record_abi)
        isempty(classes) || println("  wrap: the constructor wrapper(s) of $(length(classes)) abstract class(es) are ",
                                    "refusals (C++ builds no object of a class with a pure virtual left): ",
                                    join(first(classes, 8), ", "), length(classes) > 8 ? ", …" : "")
    end
    # ...nor a destructor of one, unless through the vtable
    # (`_abstract_destructor_refusals!`).
    let classes = _abstract_destructor_refusals!(structor_refused, functions, union(structor_skipped, keys(virtual_ends)),
                                                 record_abi, _unbound_destructors(metadata))
        isempty(classes) || println("  wrap: the destructor wrapper(s) of $(length(classes)) abstract class(es) are refusals ",
                                    "(no call through the vtable in the library, and the class's own destructor is never the ",
                                    "object's): ", join(first(classes, 8), ", "), length(classes) > 8 ? ", …" : "")
    end
    # The pure virtual member functions refused at emission, for the report.
    vtable_refusals = String[]
    # The functions refused for a `long double` or binary128 scalar by value,
    # each with the types it crosses (`_report_unheld_floats`).
    unheld_float_refusals = Dict{String,Vector{String}}()
    # The virtual member functions still called by their symbol: no function
    # of the forced unit makes their call through the vtable, and the thunk's
    # call runs the class's own version whatever the object is
    # (`JLCSIRGenerator.static_virtual_call`). Named in the report and in
    # each one's docstring, never silent.
    static_virtuals = String[]
    isempty(virtual_ends) ||
        println("  wrap: $(length(virtual_ends)) destructor wrapper(s) call the object's own destructor, through its vtable, ",
                "as C++ `delete p` and `p->~X()` do")
    length(virtual_shadowed) == length(virtual_ends) ||
        println("  wrap: $(length(virtual_shadowed) - length(virtual_ends)) virtual member function(s) whose call a vtable call in a thunk ",
                "does not carry (a record by value) are bound to a function the build compiled, which makes the ",
                "call through the object's vtable")
    # Every name a function of the library is wrapped under, as the loop
    # derives it: a `<name>_ptr` sibling the generator adds must not be one
    # (`_string_ref_wrapper_pair`).
    library_function_names = Set{String}()
    for f in functions
        n = String(get(f, "name", ""))
        c = String(get(f, "class", ""))
        push!(library_function_names,
              _julia_function_name(get(f, "is_method", false) == true && !isempty(c) ? "$(c)_$(n)" : n,
                                   String(get(f, "mangled", n))))
    end
    # The `std::string` types this module makes a lasting string of
    # (`std_string`, `_string_maker_plans`), and each class's deleted rows,
    # read once (`_kept_string_positions`).
    string_makers = _string_maker_plans(functions, record_abi; own_types, own_skipped,
                                        taken = union(library_function_names, Set{String}(String.(defined_struct_names))),
                                        given = String[_function_types; [String(p) for c in values(override_classes)
                                                                         for m in c["methods"] for p in m["parameters"]]])
    kept_rows_cache = Dict{String,Any}()
    kept_string_functions = Set{String}()
    view_kept_functions = Set{String}()     # those that make or set a view of characters (`_view_keeping`)
    # The functions the loop emits, as the overload questions see them.
    dispatch_functions = Any[_declared_structor(f) for f in functions
                             if !(String(get(f, "mangled", "")) in rvalue_shadowed) &&
                                !(String(get(f, "mangled", "")) in array_const_shadowed) &&
                                !(String(get(f, "mangled", "")) in const_shadowed) &&
                                !(String(get(f, "mangled", "")) in virtual_shadowed) &&
                                !(String(get(f, "mangled", "")) in structor_skipped)]
    # Where another overload of a name takes text at the same position, a
    # view takes no string there (`_text_overload_positions`), but for the ones
    # `_views_taking_strings` finds below, once every argument is spelled.
    text_overloads = isempty(own_views) ? Dict{String,Set{Int}}() :
        _text_overload_positions(dispatch_functions, _ccall_param_type,
            (c, ct) -> (_points_to_plain_char(c) && !_points_to_writable_char(c)) ||
                       _string_param_plan(c, record_abi; own_types, own_skipped) isa Tuple ||
                       (_function_param(c) === nothing &&
                        _view_param_plan(c, ct, dwarf_structs, record_abi; own_views, bound = _sig_type_bound) !== nothing))
    # A parameter that takes a Julia string as a view of characters, asked the
    # same way by the routing, the overload prediction and the loop: by the
    # function's symbol and the parameter's place in its metadata.
    _view_plan(mangled, raw_i, c, ct) =
        raw_i in get(text_overloads, String(mangled), _NO_POSITIONS) ? nothing :
        _view_param_plan(c, ct, dwarf_structs, record_abi; own_views, bound = _sig_type_bound)
    # Where another overload of the name takes a Julia vector of the same
    # elements at the position as something else (a pointer to them, another
    # array type), the array takes none there (`_array_overload_positions`).
    array_overloads = isempty(own_arrays) ? Dict{String,Set{Int}}() :
        _array_overload_positions(dispatch_functions, _ccall_param_type,
            (c, ct) -> begin
                ap = something(_array_reads(c), _array_writes(c), Some(nothing))
                # (A container gives way to an array, never the other way round.)
                _is_container(ap) && return nothing
                ap === nothing || return (_concrete_sig_type(ap.vector), ap.key)
                m = match(r"AbstractVector\{[A-Za-z_][A-Za-z0-9_]*\}",
                          _strict_param_spelling(ct; bound = _sig_type_bound, owners = _sig_owners, is_enum = _sig_is_enum))
                m === nothing ? nothing : (_concrete_sig_type(String(m.match)), "pointer")
            end)
    # The array of an enum whose integers another overload takes, as an array or
    # as the memory of a pointer: it takes vectors of the enum alone.
    enum_overloads = isempty(own_arrays) ? Dict{String,Set{Int}}() :
        _array_overload_positions(dispatch_functions, _ccall_param_type,
            (c, ct) -> begin
                ap = something(_array_reads(c), _array_writes(c), Some(nothing))
                _is_container(ap) && return nothing
                ap === nothing || return (_concrete_sig_type(something(ap.integers, ap.vector)), ap.key)
                m = match(r"AbstractVector\{[A-Za-z_][A-Za-z0-9_]*\}",
                          _strict_param_spelling(ct; bound = _sig_type_bound, owners = _sig_owners, is_enum = _sig_is_enum))
                m === nothing ? nothing : (_concrete_sig_type(String(m.match)), "pointer")
            end)
    _array_strict_at(mangled, raw_i, ap) = _array_strict(ap, _array_pointer_type(ap);
        integers = !(raw_i in get(enum_overloads, String(mangled), _NO_POSITIONS)) &&
                   !(raw_i in get(number_overloads, String(mangled), _NO_POSITIONS)))
    # A container's position takes its Julia value as the other functions of the
    # name leave it (`_container_overload_positions`); `:none` is not at all.
    _container_how(mangled, raw_i) = get(get(container_overloads, String(mangled), _NO_HOW), raw_i, :free)
    _taken(mangled, raw_i, ap) =
        _is_container(ap) ? (_container_how(mangled, raw_i) === :none ? nothing : ap) :
        raw_i in get(array_overloads, String(mangled), _NO_POSITIONS) ? nothing : ap
    _array_param(mangled, raw_i, c) = _taken(mangled, raw_i, _array_reads(c))
    # Where another overload of the name takes a fixed array of as many
    # elements and another tuple type at the position, each takes its own
    # exact tuple there (`_fixed_overload_positions`).
    fixed_overloads = isempty(own_fixed) ? Dict{String,Set{Int}}() :
        _fixed_overload_positions(dispatch_functions, c -> (xp = _fixed_at(c); xp === nothing ? nothing : (xp.count, xp.jtype)))
    # A `std::complex` a Julia complex number is taken for, the same way
    # (`_complex_param_plan`), as the other overloads leave it
    # (`_complex_overload_positions`).
    _complex_at(c) = _complex_param_plan(String(c), dwarf_structs, _value_struct)
    complex_overloads = any(k -> _complex_struct_type(String(k), dwarf_structs[k]) !== nothing, keys(dwarf_structs)) ?
        _complex_overload_positions(dispatch_functions, struct_types, p -> _complex_at(get(p, "c_type", "")),
                                    p -> (ct = _ccall_param_type(String(get(p, "julia_type", "Any")), String(get(p, "c_type", "")));
                                          ct in _INTEGER_CTYPES || ct in _REAL_CTYPES)) : Dict{String,Dict{Int,Symbol}}()
    # A pair or a tuple a Julia one is taken for: what the build said of each type
    # (`_tuple_plan`), and the positions that take one, once every overload's
    # arguments are spelled without them (`_tuple_positions`, below).
    tuple_plans = Dict{String,Any}(String(k) => _tuple_plan(String(k), own_tuples, dwarf_structs; value_struct = _value_struct, enum_name = _enum_name)
                                   for k in keys(own_tuples))
    tuple_takes = Dict{Tuple{String,Int},NamedTuple}()
    _tuple_at(c) = begin
        isempty(tuple_plans) && return nothing
        key = OwnershipUnit.tuple_key(String(c))
        plan = key === nothing ? nothing : get(tuple_plans, key, nothing)
        how = JLCSIRGenerator.FunctionGen.array_position(String(c))
        (plan isa NamedTuple && how in (:value, :const_ref, :rvalue_ref, :ref) && (how !== :value || plan.struct_name !== nothing)) || return nothing
        return (plan = plan, byref = how !== :value)
    end
    _fixed_param(mangled, raw_i, c) = begin
        tp = get(tuple_takes, (String(mangled), raw_i), nothing)
        tp === nothing || return (plan = tp, strict = false)
        xp = _fixed_at(c)
        xp === nothing || return (plan = xp, strict = raw_i in get(fixed_overloads, String(mangled), _NO_POSITIONS))
        cp = _complex_at(c)
        how = cp === nothing ? :none : get(get(complex_overloads, String(mangled), _NO_HOW), raw_i, :any)
        how === :none ? nothing : (plan = cp, strict = how === :exact)
    end
    # A fixed array returned by value or by `const&`, which comes back as its
    # tuple (`_fixed_return_wrapper_pair`).
    _fixed_returned(c) = begin
        xp = _fixed_of(c)
        (xp isa NamedTuple &&
         JLCSIRGenerator.FunctionGen.array_position(String(c)) in (:value, :const_ref)) ? xp : nothing
    end
    _array_out_param(mangled, raw_i, c) = _taken(mangled, raw_i, _array_writes(c))
    # The pointer an array position is checked against at a strict position:
    # the placeholder's typed pointer where the module has one.
    _array_pointer_type(ap) = (jn = _sanitize_cpp_type_name(ap.key);
        jn in placeholder_struct_names ? "Ptr{$jn}" :
        ap.kind.id in container_pointer_ids ? "Ptr{Cvoid}, Ptr{<:$(_container_at(ap.kind))}" : "Ptr{Cvoid}")
    # The pointers to such a container that functions return, typed so that
    # `RepliBuild.elements` knows what they point at (`MakersCpp.jl`).
    container_pointers = isempty(own_arrays) && isempty(own_containers) ? Dict{String,Tuple{Int,String}}() :
        _returned_container_pointers(functions, _typed_return_names(join(struct_chunks)), _sanitize_cpp_type_name, _visited_of)
    container_pointer_ids = Set{Int}(first.(values(container_pointers)))
    # An array returned by value or by `const&` that is read into a Julia vector.
    _array_returned(c) = begin
        ap = _array_read(c)
        (ap isa NamedTuple && JLCSIRGenerator.FunctionGen.array_position(String(c)) in (:value, :const_ref)) ? ap : nothing
    end
    # Where another overload of the name takes a Julia vector or tuple at the
    # position as something else, or another list, how the list takes one
    # there (`_list_overload_positions`).
    _ct_of(p) = _ccall_param_type(String(get(p, "julia_type", "Any")), String(get(p, "c_type", "")))
    _vector_types_at(p) = begin
        c = String(get(p, "c_type", ""))
        JLCSIRGenerator.FunctionGen.array_key(c) === nothing || return :any
        ct = _ct_of(p)
        (startswith(ct, "Ref{") || ct in _INTEGER_CTYPES || _function_param(c) !== nothing ||
         _string_param_plan(c, record_abi; own_types, own_skipped) isa Tuple) && return nothing
        P = _pointer_arg_type(ct, c; resolves = t -> _sig_type_bound(t) || _sig_is_enum(t), record_abi,
                              object_address = JLCSIRGenerator.FunctionGen.takes_object_address(c, dwarf_structs, record_abi))
        _pointer_vector_types(P)
    end
    # An array's position by its C type, whether or not it takes a Julia vector there.
    _array_at(c) = (ap = something(_array_reads(c), _array_writes(c), Some(nothing));
                    (ap isa NamedTuple && !_is_container(ap)) ? ap : nothing)
    beside_containers = Dict{String,Set{Int}}()
    container_overloads = isempty(own_containers) ? Dict{String,Dict{Int,Symbol}}() :
        _container_overload_positions(dispatch_functions, struct_types,
            p -> (c = String(get(p, "c_type", ""));
                  ap = something(_array_reads(c), _array_writes(c), Some(nothing)); _is_container(ap) ? ap : nothing),
            (plan, p) -> _container_beside(plan,
                _string_param_plan(String(get(p, "c_type", "")), record_abi; own_types, own_skipped) isa Tuple ? _STD_STRING_PARAM :
                _strict_param_spelling(_ct_of(p); bound = _sig_type_bound, owners = _sig_owners, is_enum = _sig_is_enum),
                # (A list or a view gives way to a `std::vector`, whatever it holds: `_vector_types_at`.)
                !_taken_before_lists(plan) &&
                (_list_of(String(get(p, "c_type", "")), _ct_of(p)) !== nothing ||
                 _elem_view_taken(String(get(p, "c_type", "")), _ct_of(p)) !== nothing) ? :any : _vector_types_at(p),
                _array_at(String(get(p, "c_type", "")))); others = beside_containers)
    # ...and an array of `std::complex` takes none of Julia's numbers where another
    # overload already takes a vector of them (`_number_overload_positions`): the
    # memory of a pointer, or a container told apart from the array by its elements.
    number_overloads = isempty(own_arrays) ? Dict{String,Set{Int}}() :
        _number_overload_positions(dispatch_functions, struct_types,
            p -> (ap = _array_at(String(get(p, "c_type", ""))); ap === nothing || ap.numbers === nothing ? nothing : ap),
            (p, mangled, raw_i) -> begin
                c = String(get(p, "c_type", ""))
                # (Two arrays are told apart by what they hold, and strings are what
                # an array of `std::string` holds.)
                JLCSIRGenerator.FunctionGen.array_key(c) === nothing ||
                    return (ap = _array_at(c); ap !== nothing && ap.text ? [_vector_element(ap.vector)] : nothing)
                cp = something(_array_reads(c), _array_writes(c), Some(nothing))
                _is_container(cp) || return _vector_types_at(p)
                e = _container_how(mangled, raw_i) === :none ? nothing : _argument_kind(cp).element
                e === nothing ? nothing : [_concrete_sig_type(e)]
            end)
    # An array whose vector goes to a pointer, beside a container (`_array_objects`).
    _array_objects_at(mangled, raw_i, c) =
        (raw_i in get(beside_containers, String(mangled), _NO_POSITIONS) &&
         raw_i in get(array_overloads, String(mangled), _NO_POSITIONS)) ?
        (ap = _array_at(c); ap === nothing ? nothing : _array_objects(ap, _array_pointer_type(ap))) : nothing
    _container_strict_at(mangled, raw_i, c, ap, was) = _container_strict(ap, _container_how(mangled, raw_i), was, _array_pointer_type(ap),
                                                                        something(_container_how_passed(c, ap), ("", ""))[2])
    list_overloads = isempty(own_lists) ? Dict{String,Dict{Int,typeof(_LIST_TAKES_ALL)}}() :
        _list_overload_positions(dispatch_functions, struct_types,
                                 p -> _list_of(String(get(p, "c_type", "")), _ct_of(p)), _vector_types_at,
                                 p -> _fixed_at(String(get(p, "c_type", ""))) !== nothing)
    _list_param(mangled, raw_i, c, ct) = begin
        lp = _list_of(c, ct)
        lp === nothing && return nothing
        how = get(get(list_overloads, String(mangled), Dict{Int,typeof(_LIST_TAKES_ALL)}()), raw_i, _LIST_TAKES_ALL)
        how == _LIST_TAKES_NONE ? nothing : (plan = lp, how = how)
    end
    # A view of elements takes a Julia vector as a list does: none where another
    # overload of the name already takes one there (a `std::vector`, a pointer to the same
    # elements, a list, a container), and one of exactly its elements beside another view.
    elem_view_overloads = isempty(own_elem_views) ? Dict{String,Dict{Int,typeof(_LIST_TAKES_ALL)}}() :
        _list_overload_positions(dispatch_functions, struct_types,
                                 p -> _elem_view_taken(String(get(p, "c_type", "")), _ct_of(p)),
                                 p -> (_list_of(String(get(p, "c_type", "")), _ct_of(p)) !== nothing ||
                                       _container_takes_vectors_or_text(_array_of(String(get(p, "c_type", ""))))) ? :any :
                                      _vector_types_at(p), _ -> false)
    _elem_view_param(mangled, raw_i, c, ct) = begin
        vp = _elem_view_taken(c, ct)
        vp === nothing && return nothing
        vector = get(get(elem_view_overloads, String(mangled), Dict{Int,typeof(_LIST_TAKES_ALL)}()), raw_i, _LIST_TAKES_ALL).vector
        vector === :none ? nothing : (plan = vp, how = (vector = vector, tuple = :none))
    end
    # The parameters that take a Julia string for text beside `std::string`, and a
    # `Ref` of one where the function writes it, `std::string&` too (`_text_positions`):
    # asked by the routing, the prediction and the loop by symbol and place.
    _text_at(p) = begin
        c = String(get(p, "c_type", ""))
        so = _string_out_plan(c, record_abi; own_types, own_skipped)
        so === nothing || return (form = _STRING_REF, key = so.plan[1], plan = nothing, out = so)
        tp = _text_of(c)
        (tp !== nothing && tp.builds) || return nothing
        pos = JLCSIRGenerator.FunctionGen.array_position(c)
        # By value a view is the module's struct of it, and an object one the wrapper can pass.
        pos === :value && !(tp.view ? (tp.laid && _ct_of(p) == tp.T) : _own_kind(c) !== nothing) && return nothing
        pos === :ref && tp.view && return nothing
        return (form = pos === :ref ? _STRING_REF : "AbstractString", key = tp.key, plan = tp, out = nothing)
    end
    # What a smart pointer points at in this module: its struct for the class the build's compiler
    # named (`sp::Box`: a record of the debug information's, in that scope),
    # and the structs of the bases it begins with.
    _pointee_struct(name) = begin
        FG = JLCSIRGenerator.FunctionGen
        full = String(name)
        for cand in FG._scope_suffixes(full)
            key = haskey(dwarf_structs, cand) ? String(cand) : nothing
            if key === nothing
                want = _same_type_spelling(cand)
                hits = sort!(String[String(k) for k in keys(dwarf_structs) if _same_type_spelling(k) == want])
                isempty(hits) || (key = first(hits))
            end
            key === nothing && continue
            def = dwarf_structs[key]
            (def isa AbstractDict && get(def, "conflict", false) != true) || return nothing
            # A bare key is the class only where its scope is the one named.
            sc = get(def, "scope", nothing)
            (cand != full && sc isa AbstractString && !isempty(sc) &&
             sc != first(full, length(full) - length(cand) - 2)) && return nothing
            jn = _sanitize_cpp_type_name(key)
            jn in defined_struct_names || return nothing
            return (jn, String[b for b in _primary_bases(key) if b in defined_struct_names])
        end
        return nothing
    end
    # Every smart pointer the build described, as the wrapper holds one, with
    # the struct it points at and the bases that begins with.
    _smart_pointers_held() = begin
        out = Tuple{String,String,Vector{String}}[]
        for key in sort!(collect(keys(own_types)))
            facts = own_types[key]
            kind = facts isa AbstractDict ? _kind_from_facts(key, facts) : nothing
            (kind === nothing || kind.pointee === nothing || !kind.ends || kind.align > 16 || kind.size <= 0) && continue
            to = _pointee_struct(kind.pointee.type)
            to === nothing && continue
            jn = _sanitize_cpp_type_name(kind.key)
            held = !JLCSIRGenerator.FunctionGen._stl_by_value(kind.key) && _value_struct(jn) ? jn : "NTuple{$(kind.size), UInt8}"
            push!(out, (held, to[1], to[2]))
        end
        return out
    end
    # The parameters that take a Julia `IO` for a standard stream
    # (`_stream_positions`), and the input ones that also take text and bytes
    # (`_stream_text_positions`): asked by the routing, the prediction and the
    # loop by the function's symbol and the parameter's place in its metadata.
    stream_positions = _stream_positions(functions, stream_plans, dwarf_structs, record_abi)
    _stream_text(positions) = _stream_text_positions(dispatch_functions, positions, struct_types, (g, j) -> begin
        c = String(get(g["parameters"][j], "c_type", ""))
        # (...and a container beside it that a string or a vector may be a value of.)
        _container_takes_vectors_or_text(_array_of(c)) ||
        _takes_text_or_bytes(c, _ccall_param_type(String(get(g["parameters"][j], "julia_type", "Any")), c), dwarf_structs, record_abi)
    end)
    stream_text = _stream_text(stream_positions)
    _stream_param(mangled, raw_i) = (sp = get(stream_positions, (String(mangled), raw_i), nothing);
        sp === nothing ? nothing : (plan = sp, text = (String(mangled), raw_i) in stream_text))
    text_positions = _text_positions(dispatch_functions, struct_types, _text_at, (p, m, i) ->
        (c = String(get(p, "c_type", ""));
         _took_text(c, _ct_of(p), dwarf_structs, record_abi) ||
         _view_param_plan(c, _ct_of(p), dwarf_structs, record_abi; own_views, bound = _sig_type_bound) !== nothing || (m, i) in stream_text || _container_takes_vectors_or_text(_array_of(c))))
    _text_param(mangled, raw_i) = get(text_positions, (String(mangled), raw_i), nothing)
    text_makers = isempty(own_texts) ? Any[] : (foreach(_text_of, sort!(collect(String, keys(own_texts))));
        _text_makers(text_plans, union(library_function_names, Set{String}(String.(defined_struct_names)),
                                       Set{String}(m.name for m in values(string_makers)))))
    # The makers of a stream that lasts.
    stream_makers = _stream_maker_names(union(library_function_names, Set{String}(String.(defined_struct_names))))
    # Where another overload of a name takes its receiver, a parameter takes
    # no untyped pointer: that is the object (`_receiver_overload_positions`).
    receiver_facing = _receiver_overload_positions(dispatch_functions, struct_types)
    # A reference to a class others derive from takes their objects, except
    # where a sibling overload takes a pointer to one of them there.
    class_ref_overlaps[] = _class_ref_overlaps(dispatch_functions, _ccall_param_type, _class_ref,
        n -> Set{String}(vcat([n], first.(_ref_derived_all(n)))))
    # Members of different classes under one name and signature take their
    # own class's object (`_receiver_collision_groups`); those whose objects
    # the strict spelling cannot tell apart are refused in the dedup, by
    # symbol, naming every member of the set.
    receiver_refused = Dict{String,Vector{String}}()
    # A reference to a class also takes a held smart pointer to it, as the
    # object it points at, and a string stream's own class the module's lasting
    # stream (and an `IO`), where that moves no call of an overload beside it
    # (`_positions_taking_more`). So the overload question is asked twice where
    # there is such a position: as the wrapper spells everything without them,
    # which is what the calls of today reach, and with them.
    smart_ref_forms = Dict{Tuple{String,Int},Vector{String}}()
    _smart_ref(mangled, raw_i) = get(smart_ref_forms, (String(mangled), raw_i), _NO_FORMS)
    _predict(spellings) = _integer_width_overloads(
        dispatch_functions, struct_types, _ccall_param_type; receiver_facing, spellings, smart_ref = _smart_ref,
        derived = _sig_derived, refused = receiver_refused,
        class_ref = (m, i, c, ct, sig) -> (_class_ref_at(m, i, c, ct) === nothing ? nothing :
            _strict_param_spelling(sig; bound = _sig_type_bound, owners = _sig_owners, is_enum = _sig_is_enum,
                                   derived = _sig_ref_derived)),
        bound = _sig_type_bound, owners = _sig_owners, is_enum = _sig_is_enum,
        string_param = c -> _string_param_plan(c, record_abi; own_types, own_skipped) isa Tuple,
        object_address = c -> JLCSIRGenerator.FunctionGen.takes_object_address(c, dwarf_structs, record_abi),
        value_ref_bytes = (ct, c) -> _value_ref_bytes(ct, c, placeholder_struct_names, record_abi),
        owned_value = _owned_value, owned_ref = _owned_ref, owned_class_ref = _owned_class_ref,
        managed_ref = _managed_ref,
        function_param = (_, c) -> (fp = _function_param(c);
                                    fp === nothing ? nothing : _std_function_strict(_function_pointer_type(fp), fp.kind.size)),
        view_param = (m, i, ct, c) -> _function_param(c) === nothing && _view_plan(m, i, c, ct) !== nothing,
        array_param = (m, i, c) -> (ap = something(_array_param(m, i, c), _array_out_param(m, i, c), Some(nothing));
                                    ap === nothing ? (s = _array_objects_at(m, i, c);
                                                      s === nothing ? nothing :
                                                      (strict = was -> was == "Any" ? s : was, relaxed = identity)) :
                                    _is_container(ap) ? (strict = was -> _container_strict_at(m, i, c, ap, was),
                                                         relaxed = k -> _container_param_spelling(k, ap, _container_how(m, i))) :
                                    _array_strict_at(m, i, ap)),
        fixed_param = (m, i, c) -> _fixed_param(m, i, c),
        list_param = (m, i, ct, c) -> something(_list_param(m, i, c, ct), _elem_view_param(m, i, c, ct), Some(nothing)), stream_param = _stream_param,
        text_form = (m, i) -> (t = _text_param(m, i); t === nothing ? nothing : t.form))
    spellings = Dict{String,Any}()
    strict_int_positions = _predict(spellings)
    # A view beside other functions that take text takes a string after all where that
    # leaves every call one function (`_views_taking_strings`), and the question is asked
    # again with those.
    if !isempty(text_overloads)
        views_at = Dict{Tuple{String,Int},Tuple{String,Bool}}()
        c_types = Dict{Tuple{String,Int},Tuple{String,String}}()
        for f in dispatch_functions, (i, p) in enumerate(get(f, "parameters", Any[]))
            (at, c, ct) = ((String(get(f, "mangled", "")), i), String(get(p, "c_type", "")), _ct_of(p))
            c_types[at] = (c, ct)
            vp = _function_param(c) === nothing ? _view_param_plan(c, ct, dwarf_structs, record_abi; own_views, bound = _sig_type_bound) : nothing
            vp === nothing || (views_at[at] = (vp.key, vp.byref))
        end
        freed = _views_taking_strings(spellings, text_overloads, views_at, (m, i) -> begin
            (c, ct) = get(c_types, (m, i), ("", "Any"))
            # (Of the pointers, one to characters or bytes: a `char*` the function writes,
            # a `void*` and a reference the wrapper builds nothing for refuse a string.)
            something(get(text_positions, (m, i), nothing), (form = "",)).form == "AbstractString" || (m, i) in stream_text ||
                _container_takes_vectors_or_text(_array_of(c)) ||
                (occursin(r"^(?:Cstring|(?:Ptr|Ref)\{(?:UInt8|Int8|Cchar|Cuchar)\})$", ct) && !_points_to_writable_char(c))
        end)
        foreach(((m, i),) -> delete!(text_overloads[m], i), freed)
        isempty(freed) || (strict_int_positions = _predict(empty!(spellings)))
    end
    # Which pairs and tuples take a Julia value, as those spellings leave it, and the
    # question asked again with them.
    merge!(tuple_takes, _tuple_positions(dispatch_functions, spellings, p -> _tuple_at(get(p, "c_type", "")), (p, m, i) -> begin
        c = String(get(p, "c_type", ""))
        xp = _fixed_at(c)
        xp !== nothing ? xp.count : _list_param(m, i, c, _ct_of(p)) !== nothing ? -1 : nothing
    end))
    if !isempty(tuple_takes)
        empty!(spellings)
        strict_int_positions = _predict(spellings)
    end
    smart_wants = _smart_ref_wants(dispatch_functions, spellings, _smart_pointers_held(), _ccall_param_type,
                                   n -> _class_ref(n * "&", "Ref{$n}") === nothing ? String[] : _sig_ref_derived(n))
    # A `const&` or `&&` to a smart pointer that is made from one to a derived class
    # takes the held object such a one is, where no overload beside it would.
    for f in (isempty(own_conversions) ? () : dispatch_functions), (i, p) in enumerate(get(f, "parameters", Any[]))
        c = String(get(p, "c_type", ""))
        t = _conversion_target(c, own_conversions)
        n = t === nothing ? 0 : _value_ref_bytes(_ct_of(p), c, placeholder_struct_names, record_abi)
        (n == 0 || n != t.kind.size || _owned_ref(c) || !haskey(spellings, String(get(f, "mangled", "")))) && continue
        smart_wants[(String(get(f, "mangled", "")), i)] =
            (id = t.key, forms = ["$(_OWNED){NTuple{$n, UInt8}}", "Base.RefValue{$(_OWNED){NTuple{$n, UInt8}}}"])
    end
    taking_more = _positions_taking_more(spellings, smart_wants)
    foreach(k -> smart_ref_forms[k] = smart_wants[k].forms, taking_more)
    # Such a position, where the held object goes in: the kind of what is made there.
    _converted_at(mangled, raw_i, c, ct) = begin
        t = _conversion_target(String(c), own_conversions)
        (t !== nothing && _value_ref_bytes(ct, String(c), placeholder_struct_names, record_abi) == t.kind.size) || return nothing
        (_owned_ref(c) || (String(mangled), raw_i) in taking_more) || return nothing
        k = _own_kind(t.key)
        return k !== nothing && k.id == t.kind.id ? k : t.kind
    end
    own_streams = _string_stream_positions(functions, stream_plans, dwarf_structs, record_abi, spellings)
    merge!(stream_positions, own_streams)
    union!(stream_text, _stream_text(own_streams))
    # The constructors, which take no temporary at a stream position
    # (`_is_stream_keeping_constructor`).
    stream_constructors = isempty(stream_positions) ? Set{String}() :
        Set{String}(String(get(f, "mangled", "")) for f in functions if _is_stream_keeping_constructor(f))
    (isempty(taking_more) && isempty(own_streams)) || (strict_int_positions = _predict(empty!(spellings)))
    # What a `double` or `float` position takes of Julia's real numbers, asked of every
    # function of the name as the loop spells it (`_real_levels`).
    _number_at = (f, i) -> begin
        p = f["parameters"][i]
        (m, c, ct) = (String(get(f, "mangled", "")), String(get(p, "c_type", "")), _ct_of(p))
        s = get(spellings, m, nothing)          # (a variadic function has none: its C type)
        ap = something(_array_param(m, i, c), _array_out_param(m, i, c), Some(nothing))
        # What `::Any` stands for: a pointer or a reference, an array and a function take no
        # number; an enum, an optional and what nothing describes may.
        anything = ap !== nothing ? (_is_container(ap) && ap.form in ("optional", "variant") ? :number : :none) :
                   (_function_param(c) !== nothing || startswith(ct, r"Ptr\{|Ref\{") || ct == "Cstring") ? :none : :number
        _real_kind(s === nothing ? ct : s.types[i+s.shift], ct; is_enum = _sig_is_enum, anything)
    end
    real_levels = _real_param_levels(dispatch_functions, struct_types, _number_at, proxy_kinds)
    # The `uint8_t`-like positions that take any integer (`_fixed_integer_positions`).
    fixed_integers = _fixed_integer_positions(dispatch_functions, struct_types,
                                              (f, i) -> (_number_at(f, i), _ct_of(f["parameters"][i])), proxy_kinds)
    # A method proxy hands the raw function `obj.handle`, an untyped pointer,
    # which a strict receiver does not take: there it hands over `obj`, the
    # owning object, which the receiver's spelling names (`_sig_owners`).
    if !isempty(proxy_slots)
        listed_this = Set{String}(String(get(f, "mangled", "")) for f in dispatch_functions
                                  if !isempty(get(f, "parameters", Any[])) &&
                                     get(f["parameters"][1], "name", "") == "this")
        receiver_strict(s) = (ps = get(strict_int_positions, s, _NO_POSITIONS);
                              0 in ps || (1 in ps && s in listed_this))
        for (idx, raw, syms) in proxy_slots
            any(receiver_strict, syms) || continue
            struct_chunks[idx] = replace(struct_chunks[idx], "GC.@preserve obj $raw(obj.handle" =>
                                                             "GC.@preserve obj $raw(obj"; count = 1)
        end
    end

    # What a pointer or reference return may be typed with (`_typed_pointer_return`).
    typed_return_names = _typed_return_names(join(struct_chunks))
    union!(typed_return_names, _imported_value_type_names(dwarf_structs, _sanitize_cpp_type_name))
    # ...and with an enum this module emits: `Color*` and `Color&` are `Ptr{Color}`.
    union!(typed_return_names, _pending_enum_type_names(enum_chunks))

    # What a function takes at an argument that is a container or an array, by symbol.
    argument_kinds = Dict{String,Dict{Int,_ArgumentKind}}()
    for func in functions
        func_name = func["name"]
        mangled = func["mangled"]
        demangled = func["demangled"]

        # A move overload beside its copy overload: one Julia signature, and
        # the lvalue one is what a Julia caller means (`_rvalue_shadowed`).
        mangled in rvalue_shadowed && continue
        # An overload that reads an array beside its twin that writes it
        # (`_array_const_shadowed`).
        mangled in array_const_shadowed && continue
        # A `const` member beside its twin that is not `const`
        # (`_const_shadowed`).
        mangled in const_shadowed && continue
        # A virtual member whose call the build's forced unit makes through
        # the vtable: that function is bound under the member's name.
        mangled in virtual_shadowed && continue
        # The base-object constructor or destructor beside the complete-object
        # one: the same Julia name, and never the one a caller means.
        mangled in structor_skipped && continue

        # =========================================================
        # TIERED DISPATCH DECISION
        # =========================================================

        # Determine if we should use MLIR or ccall.
        # Tier 2 is decided by is_ccall_safe, and by what ccall would carry:
        # the Julia type a record crosses by value must be its C layout. A
        # record `_prove_julia_layout` could not reproduce is a byte blob, and
        # at 16 bytes or less a blob claims INTEGER for every SysV eightbyte
        # where the record may have SSE ones. So does a field written as bytes
        # over a float or double. The thunk lays the record out from DWARF.
        # (Above 16 bytes the record crosses in memory on both ABIs and the
        # bytes are exact. Unions and bitfield records, the `mutable` ones,
        # never reach here: `_record_natural_layout` rejects them.)
        # A `std::string` the wrapper builds for a parameter (`_string_param_plan`)
        # is passed by address and ended after the call in the Tier 2 body; a
        # `noexcept` function taking one goes there too, so the body is one.
        # A record whose padding the Julia struct holds as bytes where C has
        # a float or no register goes there too (`pad_ranges`).
        use_mlir_dispatch = !is_ccall_safe(func, dwarf_structs; record_abi=record_abi, pad_ranges=_pad_ranges) ||
                            _crosses_small_blob(func, dwarf_structs, record_abi, _blob_names) ||
                            any(p -> _string_param_plan(String(get(p, "c_type", "")), record_abi; own_types, own_skipped) isa Tuple,
                                func["parameters"])
        # A `std::function` the wrapper makes from a Julia function is built
        # before the call and ended after it in the Tier 2 body, like a string.
        use_mlir_dispatch = use_mlir_dispatch ||
                            any(p -> _function_param(String(get(p, "c_type", ""))) !== nothing, func["parameters"])
        # So is a view of characters built from a Julia string
        # (`_view_param_plan`), and a `const std::string&` return is read in
        # that body (`_string_ref_return_plan`): one body for each.
        use_mlir_dispatch = use_mlir_dispatch ||
                            any(((pi, p),) -> _view_plan(mangled, pi, String(get(p, "c_type", "")),
                                                         _ccall_param_type(String(get(p, "julia_type", "Any")), String(get(p, "c_type", "")))) !== nothing,
                                enumerate(func["parameters"])) ||
                            _string_ref_return_plan(String(get(get(func, "return_type", Dict()), "c_type", "void")), record_abi) !== nothing
        # So is an array built from a Julia vector (`_array_plan`), and one
        # returned by `const&` is read in that body.
        use_mlir_dispatch = use_mlir_dispatch ||
                            any(((pi, p),) -> _array_param(mangled, pi, String(get(p, "c_type", ""))) !== nothing ||
                                              _array_out_param(mangled, pi, String(get(p, "c_type", ""))) !== nothing,
                                enumerate(func["parameters"])) ||
                            _array_returned(String(get(get(func, "return_type", Dict()), "c_type", "void"))) !== nothing
        # So is a fixed array a Julia tuple is taken for (`_fixed_type_plan`):
        # the body makes what the call is given from it; and one returned,
        # which that body reads into its tuple.
        use_mlir_dispatch = use_mlir_dispatch ||
                            any(((pi, p),) -> _fixed_param(mangled, pi, String(get(p, "c_type", ""))) !== nothing,
                                enumerate(func["parameters"])) ||
                            _fixed_returned(String(get(get(func, "return_type", Dict()), "c_type", "void"))) !== nothing
        # So is a list of initial values made from a Julia vector or tuple
        # (`_list_plan`): made before the call and ended after it.
        use_mlir_dispatch = use_mlir_dispatch ||
                            any(((pi, p),) -> _list_param(mangled, pi, String(get(p, "c_type", "")), _ct_of(p)) !== nothing,
                                enumerate(func["parameters"]))
        # So is a view made over a Julia vector, and one returned is read there.
        use_mlir_dispatch = use_mlir_dispatch || (!isempty(own_elem_views) &&
                            (any(((pi, p),) -> _elem_view_param(mangled, pi, String(get(p, "c_type", "")), _ct_of(p)) !== nothing,
                                 enumerate(func["parameters"])) ||
                             _elem_view_returned(String(get(get(func, "return_type", Dict()), "c_type", "void")), _ct_of(get(func, "return_type", Dict()))) !== nothing))
        # A view of characters returned is read there too.
        use_mlir_dispatch = use_mlir_dispatch || (!isempty(own_views) &&
                            _text_view_returned(String(get(get(func, "return_type", Dict()), "c_type", "void")), _ct_of(get(func, "return_type", Dict()))) isa NamedTuple)
        # So are the characters a view's own member gives (`_view_characters_plan`).
        # Characters `[wrap.cstring_owned]` says the caller frees are a C string.
        view_chars = isempty(get(config.wrap.cstring_owned, func_name, "")) ?
            _view_characters_plan(func, dwarf_structs, record_abi; own_views) : nothing
        use_mlir_dispatch = use_mlir_dispatch || view_chars !== nothing
        view_keeping = _view_keeping(func, dwarf_structs, record_abi; own_views)
        # So is text built from a Julia string, or read into one (`_text_positions`).
        use_mlir_dispatch = use_mlir_dispatch || any(pi -> _text_param(mangled, pi) !== nothing, eachindex(func["parameters"])) ||
                            _text_returned(String(get(get(func, "return_type", Dict()), "c_type", "void"))) !== nothing
        # So is a smart pointer made from one to a derived class (`_converted_at`).
        use_mlir_dispatch = use_mlir_dispatch ||
                            any(((pi, p),) -> _converted_at(mangled, pi, String(get(p, "c_type", "")), _ct_of(p)) !== nothing,
                                enumerate(func["parameters"]))
        # So is a string stream made for a Julia `IO` (`_stream_positions`).
        use_mlir_dispatch = use_mlir_dispatch ||
                            any(pi -> _stream_param(mangled, pi) !== nothing, eachindex(func["parameters"]))
        # So is a call C++ declares `noexcept` that is given an object of a
        # class Julia can implement: that body keeps a Julia error C++ could
        # not throw out of it (`CxxOverrides.NoThrow`). A method's own object
        # does not ask for it: every `noexcept` getter would take a thunk.
        no_throw_scope = !isempty(override_classes) && get(func, "is_noexcept", false) == true &&
                         any(p -> get(p, "name", "") != "this" &&
                                  _override_pointee(String(get(p, "c_type", ""))) in keys(override_classes), func["parameters"])
        use_mlir_dispatch = use_mlir_dispatch || no_throw_scope
        # A virtual member function is reached through the object's vtable,
        # and only a thunk does that (`jlcs.vcall`). A `ccall` names the
        # symbol, which is `p->Class::f()`: a `noexcept` virtual was routed
        # there, and `Base_g(derived)` ran `Base::g`.
        use_mlir_dispatch = use_mlir_dispatch || mangled in virtual_symbols
        # A pure virtual member function has no symbol at all
        # (`Compiler._is_vtable_only`): its thunk is a `jlcs.vcall` and there
        # is nothing a `ccall` could name.
        vtable_only = _is_vtable_only(func)
        use_mlir_dispatch = use_mlir_dispatch || vtable_only

        # BUG FIX: Make copies to allow modification (injecting 'this', refining types) without affecting metadata
        params = copy(func["parameters"])
        return_type = copy(func["return_type"])
        # A refused constructor or destructor keeps its name and its declared
        # parameters (no VTT), and raises the reason (`_structor_bindings`).
        structor_refusal = get(structor_refused, mangled, nothing)
        structor_refusal === nothing || (params = _declared_structor(func)["parameters"])

        is_method = get(func, "is_method", false)
        is_vararg = get(func, "is_vararg", false)
        class_name = get(func, "class", "")

        # No DIE describes this symbol, and it is no alias of a function that
        # has one: the signature in hand is a guess from the name, so the
        # function is refused where it is defined (`_lacks_debug_info`), under
        # the name the loop below would have given it.
        if _lacks_debug_info(func)
            stub_name = _julia_function_name(
                is_method && !isempty(class_name) ? "$(class_name)_$(func_name)" : func_name, mangled)
            push!(func_chunks, _no_debug_info_stub(stub_name, mangled, demangled, metadata, generate_docs))
            push!(exports, stub_name)
            continue
        end

        # Constructors are emitted. The old `func_name == class_name` skip
        # only fired at global scope (`T::T`, where `class` is the bare name)
        # and silently dropped those; `ns::T::T` was emitted because `class`
        # is the qualified prefix. Both go through the same naming
        # (`$(class)_$(name)`), so a global constructor is `T_T`, not a
        # redeclaration of the struct `T`.

        # Inject missing 'this' pointer for methods.
        # A definition DIE that recorded `has_object_pointer == false` is a
        # static member: the class is a real aggregate, so the heuristic below
        # would invent a `this` and the first real argument would be read as
        # the receiver. Declaration DIEs omit the attribute, so a missing key
        # must not take this branch.
        # (`_injected_receiver`, which the overload prediction asks too.)
        this_injected = false
        let this_param = _injected_receiver(func, struct_types; params)
            this_param === nothing || (pushfirst!(params, this_param); this_injected = true)
        end

        # Replace blocklisted internal types in return type (e.g. _IO_FILE -> Cvoid)
        let bm = match(r"^(Ref|Ptr)\{(.*)\}$", get(return_type, "julia_type", ""))
            if bm !== nothing && String(bm.captures[2]) in _INTERNAL_TYPE_BLOCKLIST
                return_type["julia_type"] = "Ptr{Cvoid}"
            end
        end

        # BUG FIX: Refine return types (Ptr{Cvoid} -> Ptr{Struct})
        # If c_type indicates a pointer to a known struct, but julia_type is generic Ptr{Cvoid}, fix it.
        c_ret = get(return_type, "c_type", "")
        j_ret = get(return_type, "julia_type", "")
        
        if (j_ret == "Ptr{Cvoid}" || j_ret == "Any") && endswith(c_ret, "*")
             base_c = strip(c_ret[1:end-1])
             # Remove const/struct/class prefixes
             base_c = replace(base_c, r"^(const\s+|struct\s+|class\s+)+" => "")
             base_c = strip(base_c)
             
             if base_c in struct_types && !(base_c in _INTERNAL_TYPE_BLOCKLIST)
                 # Sanitize
                 safe_base = _sanitize_cpp_type_name(base_c)
                 return_type["julia_type"] = "Ptr{$safe_base}"
             end
        end

        # A pointer or reference return the step above left untyped takes the
        # type its declaration names (`_typed_pointer_return`): `ImGui::GetIO`
        # (`ImGuiIO&`) is `Ptr{ImGuiIO}`. Only the type: such a return never
        # becomes a `Managed` owner (`newly_typed_return` below). A reference
        # never transfers ownership, and nothing here says a pointer does.
        newly_typed_return = false
        let jt = String(get(return_type, "julia_type", "Cvoid"))
            if occursin(r"^(Ptr\{)*(Cvoid|Any)\}*$", jt)
                typed = _typed_pointer_return(String(get(return_type, "c_type", "")),
                                              typed_return_names, _sanitize_cpp_type_name)
                typed === nothing && (typed = get(container_pointers, String(get(return_type, "c_type", "")), (0, nothing))[2])
                if typed !== nothing
                    return_type["julia_type"] = typed
                    newly_typed_return = true
                end
            end
        end

        # BUG FIX: Sanitize return types that are template instantiations (e.g. Box<double> -> Box_double)
        # This handles by-value returns of template types
        ret_type_str = get(return_type, "julia_type", "Cvoid")
        if occursin(r"[<>]", ret_type_str) && !startswith(ret_type_str, "Ptr{") && !startswith(ret_type_str, "Ref{")
            # If the raw return type is an STL container, use NTuple with the
            # size the DWARF gave this instantiation (`stl_value_bytes`).
            stl_sz = JLCSIRGenerator.FunctionGen.stl_value_bytes(ret_type_str, record_abi)
            if stl_sz > 0
                return_type["julia_type"] = "NTuple{$stl_sz, UInt8}"
            elseif _stl_internal(ret_type_str)
                return_type["julia_type"] = "Ptr{Cvoid}"
            else
                safe_ret = _sanitize_cpp_type_name(ret_type_str)
                return_type["julia_type"] = safe_ret
            end
        end
        return_type["julia_type"] = _record_name_as_emitted(
            String(get(return_type, "julia_type", "Cvoid")), emitted_record_names)

        # =========================================================
        # VARARGS INTERCEPTION
        # =========================================================
        # Never for a pure virtual: the interception is a `@ccall` by name,
        # and the build makes no variadic row for one. BRANCH 1 refuses it.
        if is_vararg && !vtable_only
            # Sanitize function name for Julia (same logic as below)
            va_julia_name = func_name
            if is_method && !isempty(class_name)
                va_julia_name = "$(class_name)_$(func_name)"
            end
            va_julia_name = _julia_function_name(va_julia_name, mangled)

            overloads = get(config.wrap.varargs_overloads, func_name, Vector{Vector{String}}())
            if isempty(overloads)
                @warn "Varargs function '$func_name' has no overloads configured in [wrap.varargs]. Generating base wrapper only."
            end

            # A `long double` crossing is the same trap the plain path emits
            # below; this branch used to `continue` past it.
            va_x87 = _x87_crossings(func)
            isempty(va_x87) || (unheld_float_refusals[va_julia_name] = ["long double"])
            # ...and so is a fixed parameter the type map does not know.
            va_fixed = [p for p in params if get(p, "name", "") != "varargs..."]
            va_unmapped = _unmapped_crossings(va_fixed, String[String(get(p, "julia_type", "Any")) for p in va_fixed])
            # ...and so is anything a fixed parameter or the return crosses by
            # value that the plain path sends to a thunk: no thunk makes a
            # variadic call (`vararg_crossing_refusals`). This path had no
            # verdict on a record at all, and `take_fd_and(struct fd, int, ...)`
            # read its count from the wrong register (2026-11-28).
            va_byvalue = vararg_crossing_refusals(func, dwarf_structs; record_abi = record_abi,
                                                  pad_ranges = _pad_ranges)
            # A fixed parameter's type is a `@ccall` type position, so a C++
            # spelling there (`Ptr{TVectorT<double>}`: the receiver of a
            # variadic member of a class template) is spelled as the plain
            # path's `ccall` spells it. Any other spelling is left as it was.
            va_params = map(enumerate(params)) do (pi, p)
                jt = String(get(p, "julia_type", "Any"))
                real_level = get(get(real_levels, mangled, _NO_LEVELS), pi - (this_injected ? 1 : 0), nothing)
                real_level === nothing || return merge(p, Dict{String,Any}("real_type" => _real_param_spelling(jt, real_level)))
                pi - (this_injected ? 1 : 0) in get(fixed_integers, mangled, _NO_POSITIONS) &&
                    return merge(p, Dict{String,Any}("real_type" => "Integer"))
                (get(p, "name", "") == "varargs..." || !occursin(r"::|[<>]", jt)) && return p
                q = copy(p)
                q["julia_type"] = _resolve_forward_ptr(_ccall_param_type(jt, String(get(p, "c_type", ""))),
                                                       defined_struct_names)
                return q
            end
            va_code, va_exports = generate_vararg_wrappers(
                func_name, mangled, va_julia_name,
                va_params, return_type, overloads,
                generate_docs, demangled, :cpp,
                cstring_free=get(config.wrap.cstring_owned, func_name, ""),
                conflicts=JLCSIRGenerator.FunctionGen.conflict_crossings(func, dwarf_structs),
                trap=!isempty(va_x87) ? (n -> _x87_trap_body(n, va_x87)) :
                     !isempty(va_unmapped) ? (n -> _unmapped_trap_body(n, va_unmapped)) :
                     !isempty(va_byvalue) ? (n -> _vararg_byvalue_trap_body(n, va_byvalue)) : nothing
            )
            push!(func_chunks, va_code)
            append!(exports, va_exports)
            continue  # Skip normal wrapper generation
        end

        # Build parameter list with ergonomic types
        param_names = String[]
        param_types = String[]  # C types for ccall
        julia_param_types = String[]  # Julia types for function signature (may differ)
        needs_conversion = Bool[]
        string_plans = Any[]          # per parameter: nothing, a plan Tuple, or a reason String
        pointer_types = Union{Nothing,String}[]   # per parameter: what `pointer_arg` is told (`_pointer_arg_type`)
        cstring_args = Union{Nothing,String}[]    # per parameter: the `ccall` path's string conversion (`_cstring_param_arg`)
        value_ref_params = Bool[]                 # per parameter: also takes a `Ref` of a value's bytes (`_value_ref_bytes`)
        own_plans = Any[]                         # per parameter: nothing, or (:address | :lend, kind) for a by-value object
        function_params = Any[]                   # per parameter: nothing, or the plan of a `std::function` a Julia function is taken for
        view_plans = Any[]                        # per parameter: nothing, or the plan of a view of characters a string is taken for (`_view_param_plan`)
        array_params = Any[]                      # per parameter: nothing, or the plan of an array a Julia vector is taken for (`_array_plan`)
        array_outs = Any[]                        # per parameter: nothing, or the plan of an array the function writes, read back into the Julia vector
        fixed_params = Any[]                      # per parameter: nothing, or the plan of a fixed array a Julia tuple is taken for (`_fixed_type_plan`)
        container_took = String[]                 # per parameter: the type it is spelled by without `_container_plan`
        list_params = Any[]                       # per parameter: nothing, or the plan of a list of initial values a Julia vector or tuple is taken for (`_list_plan`)
        elem_view_params = Any[]                  # per parameter: nothing, or the plan of a view of elements a Julia vector is taken for (`_elem_view_plan`)
        stream_params = Any[]                     # per parameter: nothing, or the standard stream a Julia `IO` is taken for (`_stream_positions`)
        text_params = Any[]                       # per parameter: nothing, or what a Julia string, or a `Ref` of one, becomes (`_text_positions`)
        converted_params = Any[]                  # per parameter: the kind a smart pointer to a derived class is made into (`_converted_at`)
        smart_params = Bool[]                     # per parameter: a reference that also takes a held smart pointer to its class (`_smart_ref_forms`)
        class_refs = Union{Nothing,String}[]      # per parameter: nothing, or the class a reference to a class others derive from names (`_class_ref_name`)

        # The types this module emits that the function's own signature
        # names: its body is written with them (`pointer_arg(Ptr{state}, …)`,
        # `E(x)`), so a parameter of the same name (`struct state *state`)
        # would be read in their place.
        own_type_names = Set{String}()
        for t in Iterators.flatten(((String(get(return_type, "julia_type", "")),),
                                    (_ccall_param_type(p["julia_type"], get(p, "c_type", "")) for p in params)))
            for m in eachmatch(r"[A-Za-z_][A-Za-z0-9_]*", t)
                (m.match in defined_struct_names || _sig_is_enum(m.match)) && push!(own_type_names, String(m.match))
            end
        end

        for (i, param) in enumerate(params)
            # The library's name, as an identifier, where it can be an
            # argument's name (`_argument_name`); unique among the parameters
            # (a duplicate is a syntax error).
            safe_name = _argument_name(make_cpp_identifier(param["name"]), i;
                                       taken = param_names, avoid = own_type_names)
            push!(param_names, safe_name)
            actual_c_type = _ccall_param_type(param["julia_type"], get(param, "c_type", ""))
            push!(param_types, actual_c_type)

            # The ergonomic Julia type: any Integer for a C integer, `Any` for
            # a pointer (so a `Managed` object, a `Ref`, a `String` pass through
            # `Base.unsafe_convert`) and for a name this module never emitted
            # (an enum, an STL internal; an unbound name in a signature kills
            # the module at include, see `_type_name_bound`). At a position an
            # overload set disagrees on (`strict_int_positions`) the type is
            # the one that tells the overloads apart (`_strict_param_spelling`):
            # the C width, the pointer's target, the enum.
            raw_i = i - (this_injected ? 1 : 0)
            strict = raw_i in get(strict_int_positions, mangled, _NO_POSITIONS)
            # The object (`this`, injected or listed): strict only where
            # members of other classes share the name and signature
            # (`_receiver_collision_groups`), and then a derived class's
            # object passes too.
            is_receiver = i == 1 && (this_injected || get(param, "name", "") == "this")
            # A `std::string` taken by `const&` or by value: a Julia string, or
            # the address of an existing object (`_STD_STRING_PARAM`), the
            # spelling the prediction above used for this position.
            splan = _string_param_plan(String(get(param, "c_type", "")), record_abi; own_types, own_skipped)
            push!(string_plans, splan)
            # A container taken by value crosses by address: spelled as a
            # pointer (`_by_address_ctype`), as the prediction spelled it.
            # So does any other record the thunk takes by the caller's
            # object's address (`takes_object_address`).
            object_address = JLCSIRGenerator.FunctionGen.takes_object_address(
                String(get(param, "c_type", "")), dwarf_structs, record_abi)
            # A reference to a smart pointer also takes a `Ref` of the bytes
            # one is returned as (`_value_ref_bytes`).
            value_ref_bytes = _value_ref_bytes(actual_c_type, String(get(param, "c_type", "")),
                                               placeholder_struct_names, record_abi)
            push!(value_ref_params, value_ref_bytes > 0)
            # What C++ does with a by-value argument of this type, where the
            # build asked its compiler (`_ownership_kind`): `:address`, the
            # call takes the address of a temporary the wrapper makes
            # (`CxxObjects.byvalue`); `:lend`, the thunk makes the temporary
            # and the wrapper lends it the caller's value or object
            # (`CxxObjects.lend`).
            # A `std::function` a Julia function is taken for: the body makes
            # the object (`CxxFunctions.function_arg`), which also takes an
            # existing one as the position always did.
            fparam = _function_param(String(get(param, "c_type", "")))
            push!(function_params, fparam)
            # A view of characters (`std::string_view`, a library's own) by
            # value or by `const&`: a Julia string too, built into a view for
            # the length of the call (`_view_param_plan`).
            vplan = (splan isa Tuple || fparam !== nothing) ? nothing :
                    _view_plan(mangled, raw_i, String(get(param, "c_type", "")), actual_c_type)
            push!(view_plans, vplan)
            # An array (a `std::vector`) by value, by `const&` or by `&&`: a
            # Julia vector too, copied into a C++ object for the length of
            # the call (`_array_plan`, `CxxArrays.array_arg`), which also
            # takes what the position took before.
            aplan = (splan isa Tuple || fparam !== nothing || vplan !== nothing) ? nothing :
                    _array_param(mangled, raw_i, String(get(param, "c_type", "")))
            push!(array_params, aplan)
            # ...and one by a reference that is not `const`, which the
            # function writes: the same copy in, and what it left is written
            # back into the Julia vector after the call
            # (`CxxArrays.array_inout`, `written!`).
            wplan = (splan isa Tuple || fparam !== nothing || vplan !== nothing || aplan !== nothing) ? nothing :
                    _array_out_param(mangled, raw_i, String(get(param, "c_type", "")))
            push!(array_outs, wplan)
            # (One spelling for the signature, whichever way the array goes.)
            aplan === nothing && (aplan = wplan)
            # A fixed array (a `std::array`) by value or by any reference: a
            # Julia tuple too, or a `Ref` of one (`_fixed_type_plan`).
            xparam = (splan isa Tuple || fparam !== nothing || vplan !== nothing || aplan !== nothing) ? nothing :
                     _fixed_param(mangled, raw_i, String(get(param, "c_type", "")))
            push!(fixed_params, xparam === nothing ? nothing : (xparam.plan, JLCSIRGenerator.FunctionGen.array_position(String(get(param, "c_type", "")))))
            # A list of initial values (a `std::initializer_list`) by value, by
            # `const&` or by `&&`: a Julia vector or tuple too, whose elements
            # are made into one for the length of the call (`_list_plan`).
            lparam = _list_param(mangled, raw_i, String(get(param, "c_type", "")), actual_c_type)
            push!(list_params, lparam === nothing ? nothing : lparam.plan)
            # A view of elements by value, by `const&` or by `&&`: a Julia vector too, whose
            # memory the view is over for the length of the call (one spelling with the list's).
            eparam = lparam !== nothing ? nothing :
                     _elem_view_param(mangled, raw_i, String(get(param, "c_type", "")), actual_c_type)
            push!(elem_view_params, eparam === nothing ? nothing : eparam.plan)
            lparam === nothing && (lparam = eparam)
            # A standard stream by reference: a Julia `IO` too (`StreamsCpp.jl`).
            sparam = _stream_param(mangled, raw_i)
            push!(stream_params, sparam === nothing ? nothing : sparam.plan)
            # Text beside `std::string`, and a string the function writes (`TextsCpp.jl`).
            tparam = _text_param(mangled, raw_i)
            push!(text_params, tparam)
            tparam !== nothing && splan isa String && (string_plans[end] = nothing)
            let c = String(get(param, "c_type", "")), kind = (splan isa Tuple || fparam !== nothing || aplan !== nothing) ? nothing : _own_kind(c)
                FG = JLCSIRGenerator.FunctionGen
                # A class whose temporary the thunk cannot make and the
                # wrapper makes with the build's own functions (`:made`,
                # `_caller_made_class`): the thunk takes its address. With no
                # kind to make it from, the call is refused (`:unmade`).
                made = !_is_container(aplan) && _caller_made_class(c, class_raii, dwarf_structs, record_abi)
                push!(own_plans,
                      made ? ((kind === nothing || kind.align > 16 || kind.size <= 0) ? (:unmade, nothing) : (:made, kind)) :
                      kind === nothing || kind.align > 16 || kind.size <= 0 ? nothing :
                      (FG._stl_by_value(c) || object_address) ? (:address, kind) :
                      _owned_value(actual_c_type, c) ? (:lend, kind) : nothing)
            end
            sig_c_type = _by_address_ctype(actual_c_type, String(get(param, "c_type", ""));
                                           object_address, value_ref_bytes,
                                           owned_value = _owned_value(actual_c_type, String(get(param, "c_type", ""))),
                                           owned_ref = value_ref_bytes > 0 && _owned_ref(String(get(param, "c_type", ""))),
                                           owned_class_ref = _owned_class_ref(actual_c_type),
                                           managed_ref = _managed_ref(actual_c_type),
                                           smart_forms = _smart_ref(mangled, raw_i))
            # A reference to a class others derive from: their objects too
            # (`_class_ref_name`, `JITManager.ClassRef`).
            cref = (splan isa Tuple || fparam !== nothing || vplan !== nothing || aplan !== nothing ||
                    xparam !== nothing || lparam !== nothing || is_receiver) ? nothing :
                   _class_ref_at(mangled, raw_i, String(get(param, "c_type", "")), actual_c_type)
            push!(class_refs, cref)
            push!(converted_params, _converted_at(mangled, raw_i, String(get(param, "c_type", "")), actual_c_type))
            push!(smart_params, converted_params[end] === nothing && !isempty(_smart_ref(mangled, raw_i)))
            let spelled = splan isa Tuple ? _STD_STRING_PARAM :
                          fparam !== nothing ? (strict ? _std_function_strict(_function_pointer_type(fparam), fparam.kind.size) : "Any") :
                          (aplan !== nothing && strict) ? (_is_container(aplan) ?
                                                           _container_strict_at(mangled, raw_i, get(param, "c_type", ""), aplan,
                                                               _strict_param_spelling(sig_c_type; bound = _sig_type_bound, owners = _sig_owners,
                                                                                      is_enum = _sig_is_enum)) :
                                                           _array_strict_at(mangled, raw_i, aplan)) :
                          _object_param_spelling(sig_c_type, strict, is_receiver, cref; bound = _sig_type_bound,
                                                 owners = _sig_owners, is_enum = _sig_is_enum,
                                                 derived = _sig_derived, ref_derived = _sig_ref_derived)
                if aplan === nothing && strict && spelled == "Any"
                    spelled = something(_array_objects_at(mangled, raw_i, String(get(param, "c_type", ""))), spelled)
                end
                push!(container_took, spelled)
                # What this argument is, for the refusals (`_container_overlap_stubs`).
                let c = String(get(param, "c_type", "")), kp = something(_array_reads(c), _array_writes(c), Some(nothing))
                    kp isa NamedTuple && (get!(() -> Dict{Int,_ArgumentKind}(), argument_kinds, mangled)[i] = _argument_kind(kp))
                end
                final = vplan !== nothing ? _view_param_spelling(spelled) :
                        (aplan !== nothing && !strict) ? (_is_container(aplan) ?
                            _container_param_spelling(spelled, aplan, _container_how(mangled, raw_i)) : _array_param_spelling(spelled)) :
                        xparam !== nothing ? _fixed_param_spelling(spelled, xparam.plan, xparam.strict) :
                        lparam !== nothing ? _list_param_spelling(spelled, lparam.plan, lparam.how) :
                        sparam !== nothing ? _stream_param_spelling(spelled, sparam.plan, sparam.text) :
                        tparam !== nothing ? _with_text_form(spelled, tparam.form) : spelled
                # Another overload's receiver is here: the object is not this
                # parameter's (`_receiver_overload_positions`).
                raw_i in get(receiver_facing, mangled, _NO_POSITIONS) && (final = _untyped_pointer_dropped(final))
                push!(julia_param_types, final)
            end
            # A `double` or `float` takes any real number no sibling takes (`_real_levels`),
            # converted in the body as an integer is.
            real_level = get(get(real_levels, mangled, _NO_LEVELS), raw_i, nothing)
            real_level === nothing || (julia_param_types[end] = _real_param_spelling(actual_c_type, real_level))
            # So does an `unsigned char`, a `signed char` or an `intN_t` with any integer
            # (`_fixed_integer_positions`).
            fixed_integer = raw_i in get(fixed_integers, mangled, _NO_POSITIONS)
            fixed_integer && (julia_param_types[end] = "Integer")
            push!(needs_conversion, actual_c_type in _INTEGER_CTYPES || real_level !== nothing || fixed_integer)
            push!(cstring_args, _cstring_param_arg(safe_name, String(get(param, "c_type", "")), actual_c_type))
            # What the Tier 2 body converts a pointer argument to. A `std::string`
            # the wrapper builds is passed by the address `string_arg` gives.
            push!(pointer_types, splan isa Tuple ? nothing :
                  cref !== nothing ? "RepliBuild.JITManager.ClassRef{$cref}" :
                  _pointer_arg_type(actual_c_type, String(get(param, "c_type", ""));
                                    resolves = t -> _sig_type_bound(t) || _sig_is_enum(t), record_abi,
                                    object_address))
        end

        # Julia function name (avoid conflicts and sanitize)
        julia_name = func_name
        if is_method && !isempty(class_name)
            julia_name = "$(class_name)_$(func_name)"
        end

        # One derivation for every function name in both generators — see
        # `_julia_function_name` (Wrapper/Utils/FunctionNames.jl).
        julia_name = _julia_function_name(julia_name, mangled)

        # Build function signature using ergonomic Julia types.
        #
        # A parameter annotation naming a type this module never emitted is fatal:
        # argument types are resolved EAGERLY at method definition, so an unbound
        # name raises UndefVarError at include and kills the entire module, not just
        # that one call. `julia_param_types` comes from DWARF, which describes plenty
        # of types the generator deliberately declines to emit (STL internals,
        # blocklisted system types), so intent and output disagree here exactly as
        # they do for the union accessors above — gate on the EMITTED set.
        #
        # Latent until DW_AT_specification merging recovered real parameter lists
        # (2026-08-09): `pugi::xml_attribute::set_name(std::basic_string_view<char,
        # std::char_traits<char>>)` had its only parameter silently dropped as an
        # unnamed declaration-DIE child, so the undeclared type never reached a
        # signature. With the merge it does — 44 uses, wrapper dead at load.
        #
        # `Any` is ABI-neutral for these: Tier 2 marshals through
        # JITManager.invoke, which packs by runtime value, and `this::Any` is
        # already the norm. Only bare identifiers are rewritten — a composed type
        # (`Ref{ImVec2}`, `Ptr{Cvoid}`) resolves through its parts and is left
        # alone. `julia_param_types` is already spelled that way
        # (`_relaxed_param_kind`, `_strict_param_spelling`); the check here is
        # the guard that keeps it so.
        param_sig_parts = String[]
        for (name, typ) in zip(param_names, julia_param_types)
            if name == "varargs..."
                push!(param_sig_parts, name)
            else
                safe_typ = (_sig_type_bound(String(typ)) || _sig_is_enum(String(typ))) ? typ : "Any"
                push!(param_sig_parts, "$name::$safe_typ")
            end
        end
        param_sig = join(param_sig_parts, ", ")

        # A virtual member the thunk calls by its symbol: `Class::f`, whatever
        # the object `this` points at is. Asked only of a virtual member with
        # a symbol; a pure one with no vtable call is a refusal below.
        static_virtual = !vtable_only && mangled in virtual_symbols &&
            JLCSIRGenerator.static_virtual_call(func, dwarf_structs, record_abi; class_raii)
        static_virtual && push!(static_virtuals, String(demangled))

        # Documentation
        doc_comment = ""
        if generate_docs
            # Build detailed argument documentation, detecting function pointers
            arg_docs = String[]
            callback_docs = String[]

            for param in params
                _param_docs!(arg_docs, callback_docs, param, metadata, registry, _callback_types)
            end
            # A `std::function` a Julia function is taken for: how it is called.
            for (fi, fparam) in enumerate(function_params)
                fparam === nothing && continue
                push!(callback_docs, "- `$(param_names[fi])`: a Julia function called as `(" *
                                     join(map(CxxFunctions.shown_type, fparam.args), ", ") *
                                     ") -> $(CxxFunctions.shown_type(fparam.ret))`, or a C++ `$(replace(fparam.key, r"[\r\n`]" => " "))` object")
            end

            # A standard stream: when the Julia `IO` is read or written.
            for (si, sp) in enumerate(stream_params)
                sp === nothing || push!(arg_docs, _stream_param_doc(param_names[si], sp,
                                                                    _stream_param(mangled, si - (this_injected ? 1 : 0)).text,
                                                                    mangled in stream_constructors))
            end

            # Advertise what the function actually returns. Every `char*` return
            # is emitted through _cstring_wrapper_pair on BOTH dispatch paths, so
            # the policy type is unconditional here — the raw pointer is reachable
            # as `<name>_ptr`, which carries its own docstring. (The C generator
            # has always done this; the C++ side did not, so all 33 of llamacpp's
            # Union-returning functions advertised `Cstring`.)
            doc_ret = String(return_type["julia_type"])
            doc_ret == "Cstring" && (doc_ret = "Union{String,Nothing}")

            # Build the docstring
            doc_parts = """
            \"\"\"
                $julia_name($param_sig) -> $doc_ret

            Wrapper for `$demangled`$(_deleting_destructor_doc(get(_NAME_SYMBOL_OF, mangled, mangled), julia_name, class_name in d0_only_classes; virtual = haskey(func, "virtual_dispatch")))$(vtable_only ? _PURE_VIRTUAL_DOC : "")$(haskey(func, "virtual_dispatch") ? _VIRTUAL_DISPATCH_DOC : "")$(static_virtual ? _STATIC_VIRTUAL_DOC : "")

            $(_arguments_doc(arg_docs))# Returns
            - `$doc_ret`"""

            # Add callback documentation if any
            doc_parts *= _callback_section(callback_docs)

            doc_parts *= """


            # Metadata
            - Mangled symbol: `$mangled`
            \"\"\"
            """

            # Chomp the heredoc's trailing newline — see the identical note in
            # GeneratorC.jl. A blank line between the docstring and `function`
            # detaches it, silently, and the function ships undocumented.
            doc_comment = chomp(doc_parts)
        end

        if structor_refusal !== nothing
            push!(func_chunks, """
            $doc_comment
            function $julia_name($param_sig)
                Base.error($(repr("ABI Safety Trap: cannot call '$julia_name' ($demangled). " * structor_refusal)))
            end
            """)
            push!(exports, julia_name)
            continue
        end

        # =========================================================
        # BRANCH 1: MLIR DISPATCH (Robust Path)
        # =========================================================
        if use_mlir_dispatch
            # One verdict for both ends: the thunk generator asks the same
            # function about the same metadata, and emits no thunk when this
            # says trap. A by-value record neither side can type (a declared-only
            # stub, `std::string_view`, a derived class with no members of its
            # own) used to become a pointer in the thunk — plausible wrong
            # answers, NaN, or a segfault — so the call is refused where it is
            # made, with the reason, and the rest of the wrapper still loads.
            # A record whose name several types share (`conflict_trap`) is
            # refused the same way: the thunk would lay out whichever one the
            # metadata kept.
            crossings = JLCSIRGenerator.FunctionGen.thunk_crossings(func, dwarf_structs, record_abi; class_raii)
            if crossings.trap !== nothing
                # Each cause explained as itself (`_thunk_trap_msg`): a `long
                # double` is no record whose layout is missing.
                trap_msg = _thunk_trap_msg(julia_name, demangled, crossings)
                if crossings.scalar_trap !== nothing
                    doc_comment = _refused_doc(doc_comment, _unheld_float_reason(crossings))
                    unheld_float_refusals[julia_name] = crossings.scalar_types
                end
                push!(func_chunks, """
                $doc_comment
                function $julia_name($param_sig)
                    Base.error($(repr(trap_msg)))
                end
                """)
                push!(exports, julia_name)
                continue
            end
            # A class the thunk takes by the address of a temporary the
            # wrapper makes (`:made`), where this position has no kind to
            # make it from: the thunk would be given the value's bytes.
            let unmade = _unmade_class_trap(julia_name, demangled, own_plans, params)
                if unmade !== nothing
                    push!(func_chunks, """
                    $doc_comment
                    function $julia_name($param_sig)
                        Base.error($(repr(unmade)))
                    end
                    """)
                    push!(exports, julia_name)
                    continue
                end
            end
            # A pure virtual member function is bound only where the thunk
            # generator will write its vtable call: with no thunk there is no
            # symbol to fall back on, so the generator is asked
            # (`vtable_only_refusal`) and its reason is the refusal.
            if vtable_only
                why = JLCSIRGenerator.vtable_only_refusal(func, dwarf_structs, record_abi; class_raii)
                if why !== nothing
                    push!(vtable_refusals, String(demangled))
                    push!(func_chunks, """
                    $doc_comment
                    function $julia_name($param_sig)
                        Base.error($(repr("ABI Safety Trap: cannot call '$julia_name' ($demangled). " *
                                          uppercasefirst(why) * ". Call the override through its own class's " *
                                          "wrapper, or keep the function out with [wrap] exclude_symbols.")))
                    end
                    """)
                    push!(exports, julia_name)
                    continue
                end
            end
            # A `std::function` returned by value is built in the caller's
            # buffer (`returned_std_function_bytes`), and only held there:
            # copied out by its bytes it may point into the buffer it left
            # (libc++ keeps a small callable inside the object), and nothing
            # would end it. Where the build did not describe the type, the
            # call is refused, with what would make it callable.
            let fn_bytes = JLCSIRGenerator.FunctionGen.returned_std_function_bytes(
                    String(get(return_type, "c_type", "void")), record_abi)
                if fn_bytes > 0
                    ret_c = String(get(return_type, "c_type", "void"))
                    k = _own_kind(ret_c; ret = true)
                    if k === nothing || !k.ends || _holder_type("NTuple{$fn_bytes, UInt8}", k) === nothing
                        key = something(JLCSIRGenerator.FunctionGen.owned_key(ret_c, dwarf_structs, record_abi; ret = true), ret_c)
                        why = k !== nothing ? "its size or alignment is not one the wrapper holds an object at" :
                              !ownership_asked ? "the library was built before RepliBuild asked its compiler about such " *
                                                 "types. Build it again (delete .replibuild_cache/project_hash) and wrap" :
                              get(own_skipped, key, "the build did not ask its compiler about the type")
                        push!(func_chunks, """
                        $doc_comment
                        function $julia_name($param_sig)
                            Base.error($(repr("ABI Safety Trap: cannot call '$julia_name' ($demangled). It returns `$ret_c` " *
                                              "by value, an object the wrapper holds where C++ built it, and cannot here: " * why * ".")))
                        end
                        """)
                        push!(exports, julia_name)
                        continue
                    end
                end
            end
            # An empty record returned by value. The thunk is void on both
            # ABIs (SysV's callee is void; Win64's returns iN and the thunk
            # discards it), and the value is the type's only instance.
            empty_ret = crossings.ret[1] === :ignore || crossings.ret[1] === :regpad

            # Build argument list for invoke: every scalar at its C width.
            # A `std::string` built for a parameter: `_rb_sN` holds the object
            # (`StdStrings.string_arg`, before the call), its address is the
            # argument, and `release!` ends it in a `finally` around the call,
            # whether the call returns or throws. A reason (old metadata, a
            # wide string) is written beside the call and the stand-in stays.
            # Where no image exports the constructor, the object is built by
            # the function the build compiled for the type
            # (`StdStrings.Builder`, `nothing` in the plan's allocator place).
            invoke_names = copy(param_names)
            # Where the function keeps a reference to the string it is given
            # (a deleted `&&` twin, `_kept_string_positions`), a Julia string
            # is refused before anything is built (`StdStrings.kept_string`).
            # The text is written by a function of its own
            # (`_string_setup_text`), never in this loop body.
            kept_positions = any(p -> p isa Tuple, string_plans) ?
                _kept_string_positions(func, record_abi, kept_rows_cache) : Set{Int}()
            (string_setup, string_syms, string_addresses, string_kept) =
                _string_setup_text(string_plans, params, param_names, kept_positions, string_makers,
                                   module_name, julia_name; view = view_keeping)
            string_kept && push!(kept_string_functions, julia_name)
            for (si, a) in string_addresses
                invoke_names[si] = a
            end
            _text_maker_of(t) = module_name * "." * (t.out !== nothing ?
                (haskey(string_makers, t.key) ? string_makers[t.key].name : "std_string") :
                something(findfirst(m -> m.plan.key == t.key, text_makers) |> k -> k === nothing ? nothing : text_makers[k].name, "std_string"))
            # Text beside `std::string` (`text_params`): `_rb_uN` is the object made of a
            # Julia string, or the argument as it came, and goes on in the argument's
            # place to where the position converts it. What the function wrote goes to
            # the `Ref` it was given once the call has returned (`written!`).
            (text_setup, text_syms, text_given, text_outs) =
                _text_setup_text(text_params, params, param_names, param_types, own_plans, julia_name;
                    maker_of = _is_stream_keeping_constructor(func) ? _text_maker_of : nothing)
            string_setup *= text_setup
            length(text_outs) >= 2 &&
                (string_setup = "$(_TXT).distinct_refs(" * join((param_names[ti] for (ti, t) in enumerate(text_params)
                                                                 if t !== nothing && t.form == _STRING_REF), ", ") * ")\n    " * string_setup)
            foreach(((ti, a),) -> invoke_names[ti] = a, text_given)
            # Julia strings where an array, a view or a list holds views of characters.
            views_at = Any[(vi, q, vi <= length(list_params) && list_params[vi] !== nothing ? "Vector{$(q.elem)}" : q.jtype)
                               for vi in eachindex(param_names)
                               for q in (array_params[vi], elem_view_params[vi], list_params[vi]) if _has_views(q)]
            (views_setup, views_syms, arg_names) = _views_setup_text(views_at, param_names)
            string_setup *= views_setup
            foreach(q -> views_plans[q[2].views.id] = q[2], views_at)
            # A by-value object the build asked its compiler about
            # (`own_plans`): `_rb_vN` is what the call is given, made before
            # the call and settled after it, whether it returns or throws.
            # C++ copies where it can and moves where it cannot; a moved
            # object is spent (`CxxObjects.byvalue`, `lend`, `settle!`).
            own_syms = String[]
            invoke_pointer_types = copy(pointer_types)
            # (A pair or a tuple by value is first made the struct it is passed as.)
            given_names = copy(param_names)
            for (xi, xp) in enumerate(fixed_params)
                (xp !== nothing && _is_tuple_plan(xp[1]) && xp[2] === :value) || continue
                sym = given_names[xi] = invoke_names[xi] = "_rb_x$(xi)"
                string_setup *= _tuple_setup(xp[1], :value, sym, param_names[xi], "")
            end
            for (vi, oplan) in enumerate(own_plans)
                oplan === nothing && continue
                (how, kind) = oplan
                ownership_kinds[kind.id] = kind
                sym = "_rb_v$(vi)"
                push!(own_syms, sym)
                if how === :address
                    string_setup *= "$sym = RepliBuild.CxxObjects.byvalue(NTuple{$(kind.size), UInt8}, " *
                                    "$(_ownership_const(kind)), LIBRARY_PATH, $(get(text_given, vi, param_names[vi])))\n    "
                    invoke_names[vi] = "$sym.ptr"
                    invoke_pointer_types[vi] = nothing
                elseif how === :made
                    # The class's own struct: its value, the object a return
                    # handed back, or `move` of it (`CxxObjects.byvalue`).
                    string_setup *= "$sym = RepliBuild.CxxObjects.byvalue($(param_types[vi]), " *
                                    "$(_ownership_const(kind)), LIBRARY_PATH, $(get(text_given, vi, given_names[vi])))\n    "
                    invoke_names[vi] = "$sym.ptr"
                    invoke_pointer_types[vi] = nothing
                else
                    string_setup *= "$sym = RepliBuild.CxxObjects.lend($(param_types[vi]), " *
                                    "$(_ownership_const(kind)), LIBRARY_PATH, $(get(text_given, vi, given_names[vi])))\n    "
                    invoke_names[vi] = "$sym.arg"
                end
            end
            # ...and a reference to a smart pointer that one to a derived class is given
            # for (`converted_params`): made for the call, or the argument as it came.
            for (vi, kind) in enumerate(converted_params)
                kind === nothing && continue
                ownership_kinds[kind.id] = kind
                sym = "_rb_v$(vi)"
                push!(own_syms, sym)
                string_setup *= "$sym = RepliBuild.CxxObjects.converted(NTuple{$(kind.size), UInt8}, " *
                                "$(_ownership_const(kind)), LIBRARY_PATH, $(param_names[vi]))\n    "
                invoke_names[vi] = "$sym.arg"
            end
            # A `std::function` parameter (`function_params`): `_rb_fN` is the
            # object the call is given, made from a Julia function or naming
            # an existing one (`CxxFunctions.function_arg`), settled after the
            # call like any by-value object. An error the Julia function kept
            # during the call is thrown once the call has returned (`checked`).
            # `keep` is the thunk's own rule for a call no C++ exception leaves.
            fn_syms = String[]
            for (fi, fparam) in enumerate(function_params)
                fparam === nothing && continue
                ownership_kinds[fparam.kind.id] = fparam.kind
                sym = "_rb_f$(fi)"
                push!(fn_syms, sym)
                by_value = JLCSIRGenerator.FunctionGen.std_function_position(String(get(params[fi], "c_type", ""))) === :value
                string_setup *= "$sym = RepliBuild.CxxFunctions.function_arg(NTuple{$(fparam.kind.size), UInt8}, " *
                                "$(_function_const(fparam.kind)), $(_function_pointer_type(fparam)), $(by_value), " *
                                "$(_is_nounwind(func)), $(param_names[fi]))\n    "
                invoke_names[fi] = "$sym.ptr"
                invoke_pointer_types[fi] = nothing
            end
            # A view of characters (`view_plans`): `_rb_tN` is the view built
            # from a Julia string (`StdStrings.view_arg`), or the argument as
            # it came. By reference the call is given its address, by value
            # its bytes as the position's own type. It is held across the
            # call, with the string it points into; there is nothing to end.
            view_syms = String[]
            for (ti, vplan) in enumerate(view_plans)
                vplan === nothing && continue
                sym = "_rb_t$(ti)"
                push!(view_syms, sym)
                string_setup *= "$sym = RepliBuild.StdStrings.view_arg($(param_names[ti]), $(vplan.size), LIBRARY_PATH, " *
                                "$(repr(vplan.symbol)), $(repr(julia_name)))\n    "
                invoke_names[ti] = vplan.byref ? "RepliBuild.StdStrings.view_pointer($sym)" :
                                                 "RepliBuild.StdStrings.view_value($(param_types[ti]), $sym)"
            end
            # An array (`array_params`): `_rb_aN` is the C++ object the call is
            # given, built from a copy of a Julia vector's elements by the
            # function the build compiled for the type, or the argument as
            # the position took it before (`CxxArrays.array_arg`). What was
            # built is ended after the call, whether it returns or throws.
            array_syms = String[]
            container_params = Tuple{Int,Any}[]
            for (ai, aplan) in enumerate(array_params)
                aplan === nothing && continue
                if _is_container(aplan)
                    push!(container_params, (ai, aplan))
                    continue
                end
                ownership_kinds[aplan.kind.id] = aplan.kind
                sym = "_rb_a$(ai)"
                push!(array_syms, sym)
                by_value = JLCSIRGenerator.FunctionGen.array_position(String(get(params[ai], "c_type", ""))) === :value
                was = something(pointer_types[ai], "Ptr{RepliBuild.JITManager.Opaque}")
                string_setup *= "$sym = RepliBuild.CxxArrays.array_arg($(aplan.jtype), NTuple{$(aplan.kind.size), UInt8}, " *
                                "$(_array_const(aplan.kind)), $(was), $(by_value), $(arg_names[ai]))\n    "
                invoke_names[ai] = "$sym.ptr"
                invoke_pointer_types[ai] = nothing
            end
            # An array the function writes (`array_outs`): `_rb_oN` is the
            # C++ object built from a copy of the caller's `Vector`, or the
            # argument as the position took it before (`CxxArrays.array_inout`).
            # When the call has returned, what it left there is written back
            # into the Julia vector (`written!`, around the call, so a call
            # that throws writes nothing); what was built is ended either way.
            # One `Vector` at two such positions is refused before anything
            # is built (`distinct_outputs`).
            out_syms = String[]
            for (oi, wplan) in enumerate(array_outs)
                wplan === nothing && continue
                if _is_container(wplan)
                    push!(container_params, (oi, wplan))
                    continue
                end
                ownership_kinds[wplan.kind.id] = wplan.kind
                sym = "_rb_o$(oi)"
                push!(out_syms, sym)
                was = something(pointer_types[oi], "Ptr{RepliBuild.JITManager.Opaque}")
                string_setup *= "$sym = RepliBuild.CxxArrays.array_inout($(wplan.jtype), NTuple{$(wplan.kind.size), UInt8}, " *
                                "$(_array_const(wplan.kind)), $(was), $(param_names[oi]))\n    "
                invoke_names[oi] = "$sym.ptr"
                invoke_pointer_types[oi] = nothing
            end
            # A fixed array (`fixed_params`): `_rb_xN` is what the call is
            # given. By value, a tuple as the array's own tuple type, or the
            # argument as the position took it (`CxxArrays.fixed_value`); by
            # reference, the address of a copy of a tuple, or of a `Ref` of
            # exactly that type, which the function may write
            # (`fixed_arg`, `fixed_out`). Nothing is built or ended. A
            # `std::complex` and a Julia number are the same case.
            # A pair or a tuple is made of a Julia one element by element, and one
            # the function writes is read back into the caller's `Ref` once the call
            # has returned (`CxxTuples`; by value it is made above).
            fixed_syms = String[]
            tuple_outs = Int[]
            for (xi, xp) in enumerate(fixed_params)
                xp === nothing && continue
                (xplan, xpos) = xp
                sym = "_rb_x$(xi)"
                if _is_tuple_plan(xplan)
                    xpos === :value && continue
                    string_setup *= _tuple_setup(xplan, xpos, sym, param_names[xi],
                                                 something(pointer_types[xi], "Ptr{RepliBuild.JITManager.Opaque}"))
                    # (A `PointerArg` is passed as it is: the call holds what is behind it.)
                    xpos === :ref ? (push!(out_syms, sym); push!(tuple_outs, xi)) : push!(fixed_syms, sym)
                    (invoke_names[xi], invoke_pointer_types[xi]) = (xpos === :ref ? "$sym.ptr" : sym, nothing)
                    continue
                end
                if xpos === :value
                    string_setup *= "$sym = RepliBuild.CxxArrays.fixed_value($(xplan.jtype), $(param_names[xi]))\n    "
                else
                    was = something(pointer_types[xi], "Ptr{RepliBuild.JITManager.Opaque}")
                    string_setup *= "$sym = RepliBuild.CxxArrays.$(xpos === :ref ? "fixed_out" : "fixed_arg")(" *
                                    "$(xplan.jtype), $(was), $(param_names[xi]))\n    "
                    invoke_pointer_types[xi] = nothing
                    push!(fixed_syms, sym)
                end
                invoke_names[xi] = sym
            end
            # A list of initial values (`list_params`): `_rb_lN` is the list
            # made over a copy of a Julia vector's or tuple's elements
            # (`CxxArrays.list_arg`), or the argument as it came. By
            # reference the call is given its address, by value its bytes as
            # the position's own type. The elements that were built are ended
            # after the call, whether it returns or throws.
            list_syms = String[]
            for (li, lplan) in enumerate(list_params)
                lplan === nothing && continue
                let q = lplan
                    while q.inner !== nothing
                        q = q.inner
                    end
                    q.kind === nothing || (ownership_kinds[q.kind.id] = q.kind)
                    hasproperty(q, :container) && foreach(k -> ownership_kinds[k.id] = k, q.container.kinds)
                end
                sym = "_rb_l$(li)"
                push!(list_syms, sym)
                string_setup *= "$sym = RepliBuild.CxxArrays.list_arg($(lplan.elem), $(_list_const(lplan)), $(arg_names[li]))\n    "
                invoke_names[li] = lplan.byref ? "RepliBuild.CxxArrays.list_pointer($sym)" :
                                                 "RepliBuild.CxxArrays.list_value($(param_types[li]), $sym)"
            end
            # A view of elements (`elem_view_params`): `_rb_wN` is the view made over the
            # Julia vector (`CxxViews.view_arg`), or the argument as it came. It is held
            # across the call, with the vector; there is nothing to end.
            for (ei, eplan) in enumerate(elem_view_params)
                eplan === nothing && continue
                ownership_kinds[eplan.kind.id] = eplan.kind
                sym = "_rb_w$(ei)"
                push!(view_syms, sym)
                by_value = JLCSIRGenerator.FunctionGen.array_position(String(get(params[ei], "c_type", ""))) === :value
                (line, invoke_names[ei]) = _elem_view_setup(sym, eplan, by_value, param_types[ei], arg_names[ei])
                string_setup *= line * "\n    "
            end
            # Any other container (`_container_plan`): `_rb_cN` is what the call is
            # given, built from a Julia value (`CxxContainers.container_arg`) or as
            # the position took it; one the function writes is read back when the
            # call has returned (`container_inout`, `written!`). What was built is
            # ended after the call, whether it returns or throws.
            container_ends = String[]
            container_syms = String[]
            container_outs = String[]
            for (ci, cplan) in container_params
                foreach(k -> ownership_kinds[k.id] = k, cplan.node.kinds)
                cc = String(get(params[ci], "c_type", ""))
                (passing, position) = (_container_how_passed(cc, cplan), JLCSIRGenerator.FunctionGen.array_position(cc))
                sym = "_rb_c$(ci)"
                (line, arg, is_address) = _container_setup(sym, cplan, passing, position,
                    something(pointer_types[ci], "Ptr{RepliBuild.JITManager.Opaque}"), param_names[ci],
                    _container_how(mangled, ci - (this_injected ? 1 : 0)) === :free, container_took[ci])
                string_setup *= line * "\n    "
                invoke_names[ci] = arg
                is_address && (invoke_pointer_types[ci] = nothing)
                push!(container_syms, sym)
                passing[1] === :bytes || push!(container_ends, position === :ref ? "$(_CTR).settle!($sym)" : "RepliBuild.CxxObjects.settle!($sym)")
                position === :ref && push!(container_outs, sym)
            end
            # A standard stream (`stream_params`): `_rb_iN` holds the string
            # stream made for a Julia `IO` (`CxxStreams.stream_arg`). What the
            # function wrote goes to the `IO` once the call has returned
            # (`written!`), and the stream is ended either way. Made last: an
            # input `IO` is read to its end here, so an argument the lines above
            # refuse leaves it unread.
            (stream_setup, stream_syms, stream_addresses) = _stream_setup_text(stream_params, param_names, pointer_types)
            string_setup *= stream_setup
            # A constructor keeps the stream: what would become a temporary is
            # refused before anything is made (`_stream_kept_text`).
            mangled in stream_constructors &&
                (string_setup = _stream_kept_text(stream_params, param_names, stream_makers, module_name, julia_name) * string_setup)
            for (ii, a) in stream_addresses
                invoke_names[ii] = a
                invoke_pointer_types[ii] = nothing
            end
            _streamed(call) = isempty(stream_syms) ? call :
                (_returns_stream(String(get(return_type, "c_type", "void"))) ?
                    (c -> "$(_STREAMS).returned($c, $(join(stream_syms, ", ")))") : identity)(
                    foldl((c, s) -> "$(_STREAMS).written!($s, $c)", stream_syms; init = call))
            length(tuple_outs) >= 2 &&
                (string_setup = "$(_TUP).distinct_outputs($(join((param_names[xi] for xi in tuple_outs), ", ")))\n    " * string_setup)
            length(out_syms) - length(tuple_outs) + length(container_outs) >= 2 &&
                (string_setup = (isempty(container_outs) ? "RepliBuild.CxxArrays" : _CTR) * ".distinct_outputs(" *
                                join((param_names[oi] for (oi, w) in enumerate(array_outs) if w !== nothing), ", ") *
                                ")\n    " * string_setup)
            # What makes or sets a view of characters keeps what it is given: text
            # that would be a copy made for the call is refused before anything is made.
            if view_keeping !== nothing
                string_setup = _view_kept_text(view_keeping, params, param_names, text_params, view_plans, _text_maker_of, julia_name) * string_setup
                occursin("StdStrings.kept_by_view(", string_setup) && push!(view_kept_functions, julia_name)
            end
            # The last line before the call: nothing between it and the call throws.
            no_throw_scope && (string_setup *= "_rb_k = RepliBuild.CxxOverrides.NoThrow()\n    ")
            _checked(call) = foldl((c, f) -> "RepliBuild.CxxFunctions.checked($f, $c)", fn_syms; init = call)
            _written(call) = foldl((c, o) -> "$(_CTR).written!($o, $c)", container_outs;
                init = foldl((c, o) -> "RepliBuild.CxxArrays.written!($o, $c)", out_syms;
                             init = foldl((c, o) -> "$(_TXT).written!($o, $c)", text_outs; init = call)))
            held = vcat(string_syms, own_syms, fn_syms, view_syms, array_syms, out_syms, list_syms, container_syms, stream_syms, text_syms, views_syms,
                        no_throw_scope ? ["_rb_k"] : String[])
            ends = String[["RepliBuild.StdStrings.release!($s)" for s in string_syms];
                          ["RepliBuild.CxxObjects.settle!($v)" for v in own_syms];
                          ["RepliBuild.CxxFunctions.settle!($f)" for f in fn_syms];
                          ["RepliBuild.CxxObjects.settle!($a)" for a in array_syms];
                          ["RepliBuild.CxxArrays.settle!($o)" for o in out_syms];
                          ["RepliBuild.CxxArrays.list_end!($l)" for l in list_syms]; container_ends;
                          ["$(_STREAMS).settle!($s)" for s in stream_syms];
                          ["$(_TXT).settle!($u)" for u in text_syms];
                          no_throw_scope ? ["RepliBuild.CxxOverrides.settle!(_rb_k)"] : String[]]
            _with_strings(call) = begin
                isempty(held) && return call
                kept = _streamed(_written(_checked("GC.@preserve $(join(held, " ")) $call")))
                isempty(ends) ? "($kept)" : "(try " * kept * " finally " * join(ends, "; ") * " end)"
            end
            # The two lines that end a body whose return is built in the
            # caller's buffer (`_rb_ret`): the call, then `value`, which makes
            # the return a Julia value (held, read, or taken). Where the
            # function also writes an array, the return is made BEFORE the
            # array is written back, inside the one `try`: written back first,
            # a result that does not fit the caller's vector raised with the
            # returned object never ended (measured: its storage stayed
            # allocated, once per call). Every other body is what it was.
            # (So does one that writes to a Julia `IO`, which may refuse.)
            # (And one that reads views, which may be over an argument: `inside`.)
            _placed_return(call, raw, value; inside::Bool = false) = isempty(out_syms) && isempty(container_outs) && isempty(stream_syms) && isempty(text_outs) &&
                                                                     !(inside && !isempty(held)) ?
                "    GC.@preserve _rb_ret $call\n    return $value" :
                "    return GC.@preserve _rb_ret " * _with_strings("($raw; $value)")
            invoke_arg_list = _tier2_invoke_args(invoke_names, param_types, needs_conversion,
                                                 emitted_enum_base, invoke_pointer_types)
            # A view's own characters are read to its end: the object is asked where that is.
            view_chars_text = view_chars === nothing || length(invoke_arg_list) != 1 ? nothing :
                _view_characters_text(view_chars, startswith(only(invoke_arg_list), "RepliBuild.JITManager.pointer_arg(") ? only(invoke_arg_list) :
                                                  "RepliBuild.JITManager.pointer_arg(Ptr{RepliBuild.JITManager.Opaque}, $(only(param_names)))", julia_name)
            # A call made through the object's vtable: one no constructor has
            # run on is refused (`JITManager.virtual_object`).
            if !static_virtual && !isempty(invoke_arg_list) &&
               (vtable_only || mangled in virtual_symbols || haskey(func, "virtual_dispatch"))
                invoke_arg_list[1] = _virtual_object_text(invoke_arg_list[1], func, demangled, heap_owned_set)
            end
            # A pointer with its length in a parameter (`[wrap.lengths]`) may point into an
            # argument, whose conversion (a string's copy) is held until it is read.
            if haskey(func, "counted")
                for (pi, a) in enumerate(invoke_arg_list)
                    startswith(a, r"RepliBuild\.JITManager\.(?:pointer_arg|virtual_object)\(") || continue
                    string_setup *= "_rb_p$pi = $a\n    "
                    invoke_arg_list[pi] = "_rb_p$pi"
                    push!(held, "_rb_p$pi")
                end
            end
            invoke_args = join(invoke_arg_list, ", ")
            jit_ret_type = return_type["julia_type"]
            jit_c_ret = get(return_type, "c_type", "void")

            # A `std::function` by value: the bytes of the buffer C++ builds
            # it in, at the DWARF's size (`returned_std_function_bytes`),
            # whatever the metadata spelled the return as.
            let fn_size = JLCSIRGenerator.FunctionGen.returned_std_function_bytes(String(jit_c_ret), record_abi)
                fn_size > 0 && (jit_ret_type = "NTuple{$fn_size, UInt8}")
            end

            # Resolve "Any" return type to the Julia struct if we have a DWARF definition
            # This is critical: invoke(name, Any, ...) creates Ref{Any}() which corrupts
            # memory when the JIT writes raw struct bytes into it.
            if jit_ret_type == "Any" && jit_c_ret != "void"
                # Every lookup reads the spelling with its top-level cv removed,
                # as `by_value_crossing` does. DWARF gives
                # `key_value_pair::key()` the return `const basic_string_view<char>`
                # and keys the record without the `const`; looked up as spelled,
                # the return stayed `Any` and the JIT refused the call, while the
                # same record crossed as a parameter (Boost.JSON, 2026-11-01).
                _bare_ret = JLCSIRGenerator.FunctionGen._strip_top_cv(jit_c_ret)
                # Enum returns first: ABI integers keyed __enum__<name> in DWARF,
                # so every struct branch below misses them and the Any sentinel
                # survived into invoke() — whose Ref{Any}() sret path throws
                # UndefRefError (found live: tinyxml2 XMLDocument::Parse → XMLError).
                # The generated @enum type is a Julia primitive type, so
                # _invoke_call takes the scalar ccall path with it.
                stl_size = _stl_internal(_bare_ret) ? JLCSIRGenerator.FunctionGen.stl_value_bytes(_bare_ret, record_abi) : 0
                if haskey(dwarf_structs, "__enum__$(_bare_ret)")
                    jit_ret_type = _sanitize_cpp_type_name(_bare_ret)
                elseif stl_size > 0
                    jit_ret_type = "NTuple{$stl_size, UInt8}"
                elseif _stl_internal(_bare_ret)
                    info = get(dwarf_structs, _bare_ret, nothing)
                    bs = isnothing(info) ? 0 : (let s = string(get(info, "byte_size", "0x0")); startswith(s, "0x") ? parse(Int, s[3:end], base=16) : parse(Int, s) end)
                    jit_ret_type = bs > 0 ? "NTuple{$bs, UInt8}" : "Ptr{Cvoid}"
                elseif haskey(dwarf_structs, _bare_ret)
                    jit_ret_type = _sanitize_cpp_type_name(_bare_ret)
                else
                    # Fuzzy match: DWARF keys may have trailing " >" nesting artifacts
                    matched_key = _fuzzy_dwarf_lookup(_bare_ret, dwarf_structs)
                    if matched_key !== nothing
                        stl_size = _stl_internal(matched_key) ? JLCSIRGenerator.FunctionGen.stl_value_bytes(matched_key, record_abi) : 0
                        if stl_size > 0
                            jit_ret_type = "NTuple{$stl_size, UInt8}"
                        elseif _stl_internal(matched_key)
                            info = dwarf_structs[matched_key]
                            bs = let s = string(get(info, "byte_size", "0x0")); startswith(s, "0x") ? parse(Int, s[3:end], base=16) : parse(Int, s) end
                            jit_ret_type = bs > 0 ? "NTuple{$bs, UInt8}" : "Ptr{Cvoid}"
                        else
                            jit_ret_type = _sanitize_cpp_type_name(matched_key)
                        end
                    end
                end
            end

            # A return still `Any` is one no Julia type was resolved for.
            # `invoke` refuses it at the call ("unresolved `Any` sentinel"), so
            # the function was uncallable anyway; refuse it where it is
            # defined, as the other ABI traps do, and compile no thunk for it.
            if jit_ret_type == "Any" && jit_c_ret != "void" && !empty_ret
                push!(func_chunks, """
                $doc_comment
                function $julia_name($param_sig)
                    Base.error($(repr(_unresolved_return_trap_msg(julia_name, demangled, jit_c_ret))))
                end
                """)
                push!(exports, julia_name)
                continue
            end

            requires_jit = true
            push!(needed_function_thunks, mangled)

            # Determine if we need the return type overload of invoke
            # Void returns: invoke(name, args...)
            # Struct returns: invoke(name, RetType, args...)
            is_void_ret = jit_ret_type == "Cvoid" || jit_c_ret == "void" || empty_ret
            # What the Julia function returns after a void call for an empty
            # record: its singleton when the type is emitted, else `nothing`.
            empty_ret_val = !empty_ret ? "" :
                (jit_ret_type in defined_struct_names ? "$(jit_ret_type)()" : "nothing")
            ret_stmt(call) = string_setup * (empty_ret ? "$call\n    return $empty_ret_val" : "return $call")

            # A `char*` return gets the same policy here as on the ccall path.
            # The tier decides how the call is MADE; it does not get to decide
            # how the result is presented (see _cstring_wrapper_pair).
            is_cstring_ret = !is_void_ret && jit_ret_type == "Cstring"
            cstring_free_sym = is_cstring_ret ?
                get(config.wrap.cstring_owned, func_name, "") : ""
            counted = is_void_ret ? nothing :
                _counted_plan(func, param_sig_parts, param_names, this_injected ? 1 : 0, String(jit_ret_type),
                              get(config.wrap.cstring_owned, func_name, ""))
            # A `const std::string&` return is read into a `String` where the
            # library keeps it, with the address under `<name>_ptr`
            # (`_string_ref_return_plan`): presented like a `char*` return.
            string_ref_reader = (is_void_ret || is_cstring_ret) ? nothing :
                                _string_ref_return_plan(String(jit_c_ret), record_abi)
            string_ref_ptr = string_ref_reader !== nothing && !("$(julia_name)_ptr" in library_function_names)

            # A record C++ returns through a hidden pointer it constructs
            # into (`DW_CC_pass_by_reference`): the thunk builds it in the
            # caller's buffer, `<m>_thunk_inplace`. The same predicate the
            # thunk generator asks, so the call and the thunk always agree.
            # The wrapper allocates the buffer (`return_slot`), keeps it
            # where it is across the call, and returns its value: the Julia
            # return type is what it was.
            in_place = !is_void_ret && !is_cstring_ret &&
                       JLCSIRGenerator.FunctionGen.returns_in_caller_buffer(func, dwarf_structs, record_abi)
            # A `std::string` built there is read into a `String` and ended
            # (`_string_return_plan`, `StdStrings.take_string!`), or keeps
            # its bytes with the reason written beside the call.
            string_plan = in_place ? _string_return_plan(jit_c_ret, record_abi; own_types) : nothing
            # Text beside `std::string` is read into a `String` the same way.
            text_ret = (is_void_ret || is_cstring_ret) ? nothing : _text_returned(String(jit_c_ret))
            text_ret === nothing || (string_plan = nothing)
            # An object that has to be ended (the build asked its compiler:
            # `_ownership_kind`) stays where C++ built it: the wrapper returns
            # the storage itself, a `CxxObjects.Owned`, whose finalizer runs
            # the type's destructor. C++ never moves such an object by its
            # bytes, and neither does the wrapper. A type with nothing to end
            # is returned as its value, as before.
            own_ret = (in_place && !(string_plan isa Tuple)) ? _own_kind(jit_c_ret; ret = true) : nothing
            own_holder = (own_ret !== nothing && own_ret.ends) ? _holder_type(String(jit_ret_type), own_ret) : nothing
            owned_ret = own_holder !== nothing
            owned_ret && (ownership_kinds[own_ret.id] = own_ret)
            in_place_doc = owned_ret ? _owned_return_doc(doc_comment, "$(_OWNED){$own_holder}") : doc_comment
            # A return that has to be ended, or that nothing could say need
            # not be, and that the wrapper cannot hold: it says so beside
            # the call, and the wrap report counts it. Only where the build
            # asked (`ownership_asked`): older metadata wraps as it did.
            unheld_note = ""
            if in_place && !owned_ret && !(string_plan isa Tuple) && ownership_asked
                ukey = JLCSIRGenerator.FunctionGen.owned_key(String(jit_c_ret), dwarf_structs, record_abi; ret = true)
                why = ukey === nothing ? nothing :
                      own_ret === nothing ? get(own_skipped, ukey, "the build did not ask its compiler about the type") :
                      own_ret.ends ? "the wrapper has no plain struct of its size to keep it in " *
                                     "(a record emitted mutable, a factory class, or an alignment above 16)" : nothing
                if why !== nothing
                    unheld_note = "    # C++ `$(replace(ukey, r"[\r\n]" => " "))` is returned as a copy of its bytes, and nothing ends it: " *
                                  "$(replace(why, r"[\r\n]" => " "))\n"
                    push!(unheld_returns, julia_name)
                end
            end
            in_place_body(call, raw) = owned_ret ?
                ((string_plan isa String ?
                     "    # $(replace(string_plan, "returned as its raw bytes" => "returned as the C++ object, not read into a String"))\n" : "") *
                 "    " * string_setup * "_rb_ret = RepliBuild.CxxObjects.slot($own_holder, " *
                 "$(_ownership_const(own_ret)), LIBRARY_PATH)\n" *
                 _placed_return(call, raw, "RepliBuild.CxxObjects.born!(_rb_ret)")) :
                (string_plan isa String ? "    # $(string_plan)\n" : "") * unheld_note *
                "    " * string_setup * "_rb_ret = RepliBuild.JITManager.return_slot($jit_ret_type)\n" *
                _placed_return(call, raw, string_plan isa Tuple ?
                    "RepliBuild.StdStrings.take_string!(_rb_ret, $(_reader_literal(string_plan[1])), " *
                    "LIBRARY_PATH, $(repr(string_plan[2])), $(repr(julia_name)))" :
                    "RepliBuild.JITManager.slot_value(_rb_ret)")
            in_place_args = isempty(invoke_args) ? "RepliBuild.JITManager.slot_address(_rb_ret)" :
                            "RepliBuild.JITManager.slot_address(_rb_ret), $invoke_args"
            # An array (a `std::vector`) the build's compiler described
            # (`_array_plan`) comes back as a Julia vector, a copy of its
            # elements. By value it is built in the caller's buffer, read
            # there and ended (`CxxArrays.take!`), and the object itself stays
            # reachable as `<name>_held`, which is what `<name>` returned
            # before. By `const&` it is read where the library keeps it, with
            # the address under `<name>_ptr`, like a `const std::string&`.
            array_ret = (is_void_ret || is_cstring_ret || string_ref_reader !== nothing || string_plan isa Tuple) ? nothing :
                        _array_returned(String(jit_c_ret))
            array_by_ref = array_ret !== nothing &&
                           JLCSIRGenerator.FunctionGen.array_position(String(jit_c_ret)) === :const_ref
            array_by_value = array_ret !== nothing && !array_by_ref && in_place
            array_ref_ptr = array_by_ref && !("$(julia_name)_ptr" in library_function_names)
            array_held = array_by_value && owned_ret && !("$(julia_name)_held" in library_function_names)
            (array_by_ref || array_by_value) && (ownership_kinds[array_ret.kind.id] = array_ret.kind)
            # Any other container comes back as its Julia value the same way
            # (`CxxContainers.take!`, `read`); one C++ returns by its bytes (an
            # optional of plain data) is read from them (`read_value`), and its
            # `<name>_held` is the wrapper's struct.
            container_ret = _is_container(array_ret) && (array_by_ref || array_by_value || !in_place) ? array_ret : nothing
            container_bytes = container_ret !== nothing && !array_by_ref && !in_place
            if container_ret !== nothing
                foreach(k -> ownership_kinds[k.id] = k, container_ret.node.kinds)
                container_returns[julia_name] = container_ret.rtype
                array_held = !array_by_ref && !("$(julia_name)_held" in library_function_names)
            end
            container_def(comment, head, call, raw, within) =
                array_by_ref ? _container_ref_wrapper_pair(julia_name, param_sig, "    " * comment * "\n    " * head, call, container_ret;
                    doc_comment = _container_return_doc(doc_comment, container_ret), with_ptr = array_ref_ptr, within) :
                container_bytes ? _container_value_wrapper_pair(julia_name, param_sig, comment,
                    "    " * head * _value_return(call, c -> "$(_CTR).read_value($(container_ret.jtype), $(_container_const(container_ret.kind)), $c)", within),
                    array_held ? "    " * head * "return $call" : nothing, container_ret;
                    doc_comment = _container_return_doc(doc_comment, container_ret), held = String(jit_ret_type)) :
                _container_value_wrapper_pair(julia_name, param_sig, comment,
                    "    " * head * "_rb_ret = RepliBuild.CxxObjects.slot(NTuple{$(container_ret.kind.size), UInt8}, " *
                    "$(_ownership_const(container_ret.kind)), LIBRARY_PATH)\n" *
                    _placed_return(call, raw, "$(_CTR).take!($(container_ret.jtype), $(_container_const(container_ret.kind)), _rb_ret)"),
                    array_held ? in_place_body(call, raw) : nothing, container_ret;
                    doc_comment = _container_return_doc(doc_comment, container_ret),
                    held = owned_ret ? "$(_OWNED){$own_holder}" : String(jit_ret_type))
            array_value_def(comment, call, raw) = _array_value_wrapper_pair(
                julia_name, param_sig, comment,
                "    " * string_setup * "_rb_ret = RepliBuild.CxxObjects.slot(NTuple{$(array_ret.kind.size), UInt8}, " *
                "$(_ownership_const(array_ret.kind)), LIBRARY_PATH)\n" *
                _placed_return(call, raw, _strings_of(array_ret, "RepliBuild.CxxArrays.take!($(array_ret.jtype), $(_array_const(array_ret.kind)), _rb_ret)");
                               inside = _has_views(array_ret)),
                array_held ? in_place_body(call, raw) : nothing, array_ret;
                doc_comment = _array_return_doc(doc_comment, _strings_type(array_ret)))
            _has_views(array_ret) && (views_plans[array_ret.views.id] = array_ret)
            # Text beside `std::string`: by value read where C++ built it and ended, the
            # object itself under `<name>_held`; by `const&` read where the library
            # keeps it, with the address under `<name>_ptr`.
            text_ret !== nothing && !in_place && JLCSIRGenerator.FunctionGen.array_position(String(jit_c_ret)) === :value && (text_ret = nothing)
            text_ret === nothing || (ownership_kinds[text_ret.kind.id] = text_ret.kind)
            text_sibling = text_ret === nothing ? "" : "$(julia_name)_$(in_place ? "held" : "ptr")"
            text_with_sibling = text_ret !== nothing && !(text_sibling in library_function_names) && (!in_place || owned_ret)
            text_def(comment, head, call, raw, within) = _text_return_pair(julia_name, param_sig, comment, "    " * head, call, text_ret;
                doc_comment, with_sibling = text_with_sibling, within,
                read = !in_place ? nothing : "    " * head * "_rb_ret = RepliBuild.CxxObjects.slot($(text_ret.T), " *
                       "$(_ownership_const(text_ret.kind)), LIBRARY_PATH)\n" * _placed_return(call, raw, "$(_TXT).take!($(_text_const(text_ret)), _rb_ret)"),
                held = text_with_sibling && in_place ? in_place_body(call, raw) : nothing, held_type = "$(_OWNED){$own_holder}")
            # A fixed array (a `std::array`) the build's compiler described
            # (`_fixed_type_plan`) comes back as its tuple: by value the bytes
            # of the struct the call returns, by `const&` a copy read from the
            # address. What it returned before stays reachable as
            # `<name>_struct` and `<name>_ptr`.
            fixed_ret = (is_void_ret || is_cstring_ret || string_ref_reader !== nothing || string_plan isa Tuple ||
                         array_ret !== nothing || in_place || empty_ret) ? nothing :
                        _fixed_returned(String(jit_c_ret))
            fixed_by_ref = fixed_ret !== nothing &&
                           JLCSIRGenerator.FunctionGen.array_position(String(jit_c_ret)) === :const_ref
            # By value, the call has to return the struct of exactly the
            # array's bytes: one this module emits as a plain struct of the
            # array's size. By reference, an address.
            fixed_ret !== nothing && !fixed_by_ref &&
                !(_value_struct(String(jit_ret_type)) &&
                  JLCSIRGenerator.FunctionGen._parse_num(get(get(dwarf_structs, JLCSIRGenerator.FunctionGen._strip_top_cv(String(jit_c_ret)), Dict()), "byte_size", nothing)) ==
                  Int(get(own_fixed[fixed_ret.key], "size", -1))) && (fixed_ret = nothing)
            fixed_by_ref && !startswith(String(jit_ret_type), "Ptr{") && (fixed_ret = nothing)
            fixed_sibling = fixed_ret !== nothing &&
                            !((fixed_by_ref ? "$(julia_name)_ptr" : "$(julia_name)_struct") in library_function_names)
            fixed_def(head, call, within) = _fixed_return_wrapper_pair(julia_name, param_sig, head, call, fixed_ret, fixed_by_ref,
                                                               String(jit_ret_type);
                                                               doc_comment = _array_return_doc(doc_comment, fixed_ret.jtype),
                                                               with_sibling = fixed_sibling, within)

            # A view of elements returned by value comes back as a Julia vector, a copy of what
            # it is over; the view's own struct stays reachable as `<name>_struct`.
            elem_view_ret = (is_void_ret || is_cstring_ret || in_place || empty_ret || array_ret !== nothing || fixed_ret !== nothing) ?
                            nothing : _elem_view_returned(String(jit_c_ret), String(jit_ret_type))
            elem_view_ret === nothing || (ownership_kinds[elem_view_ret.kind.id] = elem_view_ret.kind)
            _has_views(elem_view_ret) && (views_plans[elem_view_ret.views.id] = elem_view_ret)
            elem_view_def(head, call, within) = _elem_view_return_pair(julia_name, param_sig, head, call, elem_view_ret, String(jit_ret_type);
                doc_comment = _array_return_doc(doc_comment, _strings_type(elem_view_ret)),
                with_struct = !("$(julia_name)_struct" in library_function_names), within)
            # A view of characters comes back as a `String`, a copy of what it is over; the
            # view itself stays reachable as `<name>_struct`, or `<name>_ptr` for a `const&`.
            text_view_ret = (isempty(own_views) || is_void_ret || is_cstring_ret || in_place || empty_ret) ? nothing :
                            _text_view_returned(String(jit_c_ret), String(jit_ret_type))
            text_view_sibling = text_view_ret isa NamedTuple &&
                                !(_text_view_sibling(julia_name, text_view_ret) in library_function_names)
            text_view_def(head, call, within) = _text_view_return_pair(julia_name, param_sig, head,
                call, param_names, text_view_ret, String(jit_ret_type); doc_comment, with_sibling = text_view_sibling, within)

            if config.compile.aot_thunks
                # AOT dispatch is the JIT dispatch with a different way of
                # finding the function: `invoke_aot` takes the thunks handle and
                # dlsyms it, `invoke` asks the JIT engine. Everything after that
                # — argument marshalling, scalar-vs-sret return convention,
                # pending-exception check — is shared code in JITManager.
                #
                # This branch used to emit all of that inline, and both copies
                # drifted from the originals. Marshalling forgot AbstractString
                # and boxed Ref, so string arguments raised
                # `unsafe_convert(Ptr{UInt8}, ::Cstring)`. Worse, the return
                # convention was chosen by testing the type's NAME against a
                # hardcoded list of scalar spellings — but RepliBuild emits
                # enums as real primitive types, so `isprimitivetype(XMLError)`
                # is true while the string "XMLError" matches no list entry and
                # never could. An `i32 (void**)` thunk was then called as
                # `void (i32*, void**)`, which reads args_ptr out of the
                # register holding the return buffer: a segfault inside the
                # thunk for every enum-returning function in every C++ package.
                #
                # Both were the same mistake — approximating, in generated text,
                # a question the type system answers exactly at the call site.
                # Neither is fixable here; only delegation fixes them.
                # The thunks .so is fully linked the moment `__init__` dlopens
                # it, and this generator knows every thunk name right here — so
                # the address is a load-time fact, not a per-call question.
                # Passing `(handle, name)` made every call re-answer it through a
                # lock and a Dict that re-hashed the ~40-char symbol: measured on
                # hello_world, 37.3 ns of a 53.6 ns call, against 3.5 ns for the
                # thunk itself. The slot is filled once in `__init__`; see
                # `_aot_thunk_slot_chunk`, which derives the slots from the FINAL
                # wrapper text so a call site cannot reference one that no
                # `__init__` fills.
                _aot_slot = _aot_fptr_const_name!(aot_fptr_taken, mangled;
                    thunk = JLCSIRGenerator.FunctionGen.thunk_symbol(mangled, in_place)) * "[]"
                if in_place
                    invoke_call = "RepliBuild.JITManager.invoke_aot_ptr($_aot_slot, $in_place_args)"
                elseif is_void_ret
                    invoke_call = if isempty(invoke_args)
                        "RepliBuild.JITManager.invoke_aot_ptr($_aot_slot)"
                    else
                        "RepliBuild.JITManager.invoke_aot_ptr($_aot_slot, $invoke_args)"
                    end
                else
                    invoke_call = if isempty(invoke_args)
                        "RepliBuild.JITManager.invoke_aot_ptr($_aot_slot, $jit_ret_type)"
                    else
                        "RepliBuild.JITManager.invoke_aot_ptr($_aot_slot, $jit_ret_type, $invoke_args)"
                    end
                end

                raw_call = invoke_call
                invoke_call = _with_strings(invoke_call)
                # A return read through an address is read inside the call.
                within = _within_call(raw_call, vcat(held, fixed_syms), ends; checked = _checked, written = c -> _streamed(_written(c)))
                if counted !== nothing
                    func_def = _counted_wrapper_pair(julia_name, param_sig, counted, doc_comment,
                        "    # [Tier 2] Dispatch to MLIR AOT Thunk (Complex ABI / Packed / Union)\n    " * string_setup, invoke_call, within)
                elseif is_cstring_ret
                    _aot_head = "    # [Tier 2] Dispatch to MLIR AOT Thunk (Complex ABI / Packed / Union)\n    " * string_setup
                    func_def = _cstring_wrapper_pair(julia_name, param_sig,
                        _aot_head * "ptr = " * invoke_call,
                        _aot_head * "return " * invoke_call,
                        cstring_free_sym; doc_comment=doc_comment, head=_aot_head, within=within, text=view_chars_text)
                elseif string_ref_reader !== nothing
                    func_def = _string_ref_wrapper_pair(julia_name, param_sig,
                        "    # [Tier 2] Dispatch to MLIR AOT Thunk; the std::string is read where the library keeps it\n    " *
                        string_setup, invoke_call, string_ref_reader; doc_comment=doc_comment,
                        with_ptr=string_ref_ptr, within=within)
                elseif text_ret !== nothing
                    func_def = text_def("# [Tier 2] Dispatch to MLIR AOT Thunk; the text is read into a String",
                                        string_setup, invoke_call, raw_call, within)
                elseif container_ret !== nothing
                    func_def = container_def("# [Tier 2] Dispatch to MLIR AOT Thunk; the container is read into a Julia value",
                                             string_setup, invoke_call, raw_call, within)
                elseif array_by_ref
                    func_def = _array_ref_wrapper_pair(julia_name, param_sig,
                        "    # [Tier 2] Dispatch to MLIR AOT Thunk; the array is read where the library keeps it\n    " *
                        string_setup, invoke_call, array_ret;
                        doc_comment=_array_return_doc(doc_comment, _strings_type(array_ret)), with_ptr=array_ref_ptr, within=within)
                elseif array_by_value
                    func_def = array_value_def("# [Tier 2] Dispatch to MLIR AOT Thunk, built in the caller's buffer", invoke_call, raw_call)
                elseif fixed_ret !== nothing
                    func_def = fixed_def("    # [Tier 2] Dispatch to MLIR AOT Thunk; the std::array comes back as its tuple\n    " *
                                         string_setup, invoke_call, within)
                elseif elem_view_ret !== nothing
                    func_def = elem_view_def("    # [Tier 2] Dispatch to MLIR AOT Thunk\n    " * string_setup, invoke_call, within)
                elseif text_view_ret isa NamedTuple
                    func_def = text_view_def("    # [Tier 2] Dispatch to MLIR AOT Thunk\n    " * string_setup, invoke_call, within)
                elseif in_place
                    func_def = """
                    $in_place_doc
                    function $julia_name($param_sig)
                        # [Tier 2] Dispatch to MLIR AOT Thunk, built in the caller's buffer
                    $(in_place_body(invoke_call, raw_call))
                    end
                    """
                else
                    func_def = """
                    $doc_comment
                    function $julia_name($param_sig)
                        # [Tier 2] Dispatch to MLIR AOT Thunk (Complex ABI / Packed / Union)
                        $(ret_stmt(invoke_call))
                    end
                    """
                end
            else
                if in_place
                    invoke_call = "RepliBuild.JITManager.invoke(\"_mlir_ciface_$(JLCSIRGenerator.FunctionGen.thunk_symbol(mangled, true))\", $in_place_args)"
                elseif is_void_ret
                    invoke_call = if isempty(invoke_args)
                        "RepliBuild.JITManager.invoke(\"_mlir_ciface_$(mangled)_thunk\")"
                    else
                        "RepliBuild.JITManager.invoke(\"_mlir_ciface_$(mangled)_thunk\", $invoke_args)"
                    end
                else
                    invoke_call = if isempty(invoke_args)
                        "RepliBuild.JITManager.invoke(\"_mlir_ciface_$(mangled)_thunk\", $jit_ret_type)"
                    else
                        "RepliBuild.JITManager.invoke(\"_mlir_ciface_$(mangled)_thunk\", $jit_ret_type, $invoke_args)"
                    end
                end

                raw_call = invoke_call
                invoke_call = _with_strings(invoke_call)
                # A return read through an address is read inside the call.
                within = _within_call(raw_call, vcat(held, fixed_syms), ends; checked = _checked, written = c -> _streamed(_written(c)))
                if counted !== nothing
                    func_def = _counted_wrapper_pair(julia_name, param_sig, counted, doc_comment,
                        "    # [Tier 2] Dispatch to MLIR JIT (Complex ABI / Packed / Union)\n    " * string_setup, invoke_call, within)
                elseif is_cstring_ret
                    _jit_head = "    # [Tier 2] Dispatch to MLIR JIT (Complex ABI / Packed / Union)\n    " * string_setup
                    func_def = _cstring_wrapper_pair(julia_name, param_sig,
                        _jit_head * "ptr = " * invoke_call,
                        _jit_head * "return " * invoke_call,
                        cstring_free_sym; doc_comment=doc_comment, head=_jit_head, within=within, text=view_chars_text)
                elseif string_ref_reader !== nothing
                    func_def = _string_ref_wrapper_pair(julia_name, param_sig,
                        "    # [Tier 2] Dispatch to MLIR JIT; the std::string is read where the library keeps it\n    " *
                        string_setup, invoke_call, string_ref_reader; doc_comment=doc_comment,
                        with_ptr=string_ref_ptr, within=within)
                elseif text_ret !== nothing
                    func_def = text_def("# [Tier 2] Dispatch to MLIR JIT; the text is read into a String",
                                        string_setup, invoke_call, raw_call, within)
                elseif container_ret !== nothing
                    func_def = container_def("# [Tier 2] Dispatch to MLIR JIT; the container is read into a Julia value",
                                             string_setup, invoke_call, raw_call, within)
                elseif array_by_ref
                    func_def = _array_ref_wrapper_pair(julia_name, param_sig,
                        "    # [Tier 2] Dispatch to MLIR JIT; the array is read where the library keeps it\n    " *
                        string_setup, invoke_call, array_ret;
                        doc_comment=_array_return_doc(doc_comment, _strings_type(array_ret)), with_ptr=array_ref_ptr, within=within)
                elseif array_by_value
                    func_def = array_value_def("# [Tier 2] Dispatch to MLIR JIT, built in the caller's buffer", invoke_call, raw_call)
                elseif fixed_ret !== nothing
                    func_def = fixed_def("    # [Tier 2] Dispatch to MLIR JIT; the std::array comes back as its tuple\n    " *
                                         string_setup, invoke_call, within)
                elseif elem_view_ret !== nothing
                    func_def = elem_view_def("    # [Tier 2] Dispatch to MLIR JIT\n    " * string_setup, invoke_call, within)
                elseif text_view_ret isa NamedTuple
                    func_def = text_view_def("    # [Tier 2] Dispatch to MLIR JIT\n    " * string_setup, invoke_call, within)
                elseif in_place
                    func_def = """
                    $in_place_doc
                    function $julia_name($param_sig)
                        # [Tier 2] Dispatch to MLIR JIT, built in the caller's buffer
                    $(in_place_body(invoke_call, raw_call))
                    end
                    """
                else
                    func_def = """
                    $doc_comment
                    function $julia_name($param_sig)
                        # [Tier 2] Dispatch to MLIR JIT (Complex ABI / Packed / Union)
                        $(ret_stmt(invoke_call))
                    end
                    """
                end
            end

            func_def = _with_view_note(func_def, julia_name, text_view_ret)
            push!(func_chunks, func_def)
            push!(exports, julia_name)
            text_view_sibling && push!(exports, _text_view_sibling(julia_name, text_view_ret))
            (is_cstring_ret || counted !== nothing || (string_ref_reader !== nothing && string_ref_ptr) || array_ref_ptr) &&
                push!(exports, "$(julia_name)_ptr")
            array_held && push!(exports, "$(julia_name)_held")
            text_with_sibling && push!(exports, text_sibling)
            fixed_sibling && push!(exports, fixed_by_ref ? "$(julia_name)_ptr" : "$(julia_name)_struct")
            # A function with C linkage keeps its `<f>_safe` on this path. It
            # had one while every unmangled name took ccall, and an `extern "C"`
            # factory calls `new`, so it is never proven `nounwind`
            # (`_is_nounwind`): which tier makes the call must not decide what
            # the function offers. A mangled function has one on the ccall path
            # alone, as before.
            if !newly_typed_return && !_is_cpp_function(func) && !haskey(func, "counted")
                safe = _managed_safe_wrapper(julia_name, param_sig, param_names,
                                             String(return_type["julia_type"]), deleters, idiomatic_classes)
                safe === nothing || (push!(func_chunks, safe[1]); push!(exports, safe[2]))
            end
            continue # Skip the rest of the loop (ccall generation)
        end

        # =========================================================
        # BRANCH 2: CCALL (Fast Path) - Existing Logic
        # =========================================================
        # Every path of BRANCH 1 ends the iteration, and a pure virtual
        # always takes it. Held here because a `ccall` of its name would bind
        # nothing, or another library's function of that name.
        vtable_only && Base.error("internal error: the pure virtual `$demangled` reached the ccall path")

        # Build conversion logic for parameters
        # (What makes or sets a view of characters is given no copy of any: `_view_kept_text`.)
        conversion_code = view_keeping === nothing ? "" : _view_kept_lines(view_keeping, params, param_names, julia_name)
        ccall_param_names = String[]

        for (i, (name, c_type, needs_conv)) in enumerate(zip(param_names, param_types, needs_conversion))
            if needs_conv
                converted_name = "$(name)_c"
                push!(ccall_param_names, converted_name)

                # Generate range-checked conversion
                conversion_code *= "    $converted_name = $(_integer_arg_conversion(c_type, name))\n"
            elseif cstring_args[i] !== nothing
                # A string with `Cstring` semantics (`_cstring_param_arg`).
                converted_name = "$(name)_c"
                push!(ccall_param_names, converted_name)
                conversion_code *= "    $converted_name = $(cstring_args[i])\n"
            elseif pointer_types[i] !== nothing && c_type == "Ptr{Cvoid}" && occursin("JITManager.Declared{", pointer_types[i])
                # An object the wrapper has no Julia type for (a `std::string&`):
                # a bare `Ptr{Cvoid}` takes any object there, so this path asks
                # what a thunk's body asks.
                converted_name = "$(name)_c"
                push!(ccall_param_names, converted_name)
                conversion_code *= "    $converted_name = RepliBuild.JITManager.pointer_arg($(pointer_types[i]), $name)\n"
            elseif class_refs[i] !== nothing
                # A reference to a class others derive from: the object of a
                # derived class at its base part (`JITManager.ClassRef`),
                # which `ccall` passes at `Ref{T}` and roots.
                converted_name = "$(name)_c"
                push!(ccall_param_names, converted_name)
                conversion_code *= "    $converted_name = RepliBuild.JITManager.pointer_arg(" *
                                   "RepliBuild.JITManager.ClassRef{$(class_refs[i])}, $name)\n"
            elseif smart_params[i]
                # A reference that also takes a held smart pointer: the object
                # it points at, which `ccall` passes at `Ref{T}` and roots.
                converted_name = "$(name)_c"
                push!(ccall_param_names, converted_name)
                conversion_code *= "    $converted_name = RepliBuild.CxxObjects.referred($(c_type), $name)\n"
            else
                push!(ccall_param_names, name)
            end
        end

        ccall_args = join(ccall_param_names, ", ")

        # ccall needs tuple expression (Type1, Type2) not Tuple{Type1, Type2}
        # A position that also takes a `Ref` of a value's bytes
        # (`value_ref_params`) is an address of either: the signature admits
        # only the typed pointer and that `Ref`.
        ccall_types = if isempty(param_types)
            "()"
        else
            "($(join((value_ref_params[i] ? "Ptr{Cvoid}" : pt for (i, pt) in enumerate(param_types)), ", ")),)"  # Note: trailing comma for single-element tuples
        end

        # llvmcall needs Tuple{Type1, Type2} — built from raw param_types (no trailing comma)
        # CRITICAL: Ref{T} in Julia maps to ptr addrspace(10) in LLVM, but C++ IR uses
        # plain ptr (addrspace 0). For llvmcall we must use Ptr{T} and convert explicitly.
        llvmcall_param_types = String[]
        llvmcall_arg_names = String[]
        llvmcall_ref_args = String[]  # args that need GC.@preserve
        llvmcall_conversion_lines = String[]
        for (i, pt) in enumerate(param_types)
            arg_name = ccall_param_names[i]
            m_ref = match(r"^Ref\{(.+)\}$", pt)
            m_ptr = match(r"^Ptr\{(.+)\}$", pt)
            if m_ref !== nothing
                # Ref{T} → Ptr{T}: llvmcall sees Ref as ptr addrspace(10),
                # but C++ IR uses plain ptr (addrspace 0)
                inner_type = m_ref.captures[1]
                push!(llvmcall_param_types, "Ptr{$inner_type}")
                ptr_name = "__ptr_$(arg_name)"
                push!(llvmcall_arg_names, ptr_name)
                push!(llvmcall_ref_args, arg_name)
                push!(llvmcall_conversion_lines, "$ptr_name = Base.unsafe_convert(Ptr{$inner_type}, $arg_name)")
            elseif m_ptr !== nothing
                # Ptr{T} params: the Julia signature is relaxed to ::Any,
                # so callers may pass Ref{T} or Vector{T}. ccall auto-converts
                # via cconvert/unsafe_convert, but llvmcall doesn't.
                push!(llvmcall_param_types, pt)
                ptr_name = "__ptr_$(arg_name)"
                cc_name = "__cc_$(arg_name)"
                push!(llvmcall_arg_names, ptr_name)
                push!(llvmcall_ref_args, cc_name)  # preserve cconvert result (holds the GC root)
                push!(llvmcall_conversion_lines, "$cc_name = Base.cconvert($pt, $arg_name)")
                push!(llvmcall_conversion_lines, "$ptr_name = Base.unsafe_convert($pt, $cc_name)")
            else
                push!(llvmcall_param_types, pt)
                push!(llvmcall_arg_names, arg_name)
            end
        end
        llvmcall_types = isempty(llvmcall_param_types) ? "" : join(llvmcall_param_types, ", ")
        llvmcall_args = join(llvmcall_arg_names, ", ")
        has_ref_params = !isempty(llvmcall_ref_args)

        # Generate function body based on return type and conversions
        julia_return_type = return_type["julia_type"]
        c_return_type = return_type["c_type"]

        # Check if return type is a struct (not primitive, not pointer)
        # A `*` inside template arguments is not the return's declarator
        # (`__normal_iterator<T *, …>` is a record): `_aggregate_return_spelling`.
        is_struct_return = julia_return_type == "Any" && _aggregate_return_spelling(c_return_type) && c_return_type != "unknown"
        
        # Also detect resolved struct returns: julia_return_type was mapped to a
        # known struct name (e.g. Matrix_double_minus_1...) but is_struct_return
        # missed it because julia_return_type != "Any".
        returns_known_struct = is_struct_return ||
            haskey(julia_to_cpp_struct, julia_return_type) ||
            c_return_type in struct_types

        # Check if this is a virtual method that requires dynamic dispatch
        is_virtual = get(func, "is_virtual", false)

        # Build the llvmcall expression with proper Ref{T} → Ptr{T} handling.
        # ccall handles Ref{T} → C pointer automatically, but llvmcall sees Ref{T}
        # as ptr addrspace(10) while C++ IR uses plain ptr (addrspace 0).
        function _build_llvmcall_expr(ret_type_str, indent="        ")
            call_expr = "Base.llvmcall((LTO_IR, \"$mangled\"), $ret_type_str, Tuple{$llvmcall_types}, $llvmcall_args)"
            if !has_ref_params
                return "$(indent)return $call_expr"
            end
            lines = String[]
            for l in llvmcall_conversion_lines
                push!(lines, "$indent$l")
            end
            preserve_list = join(llvmcall_ref_args, " ")
            push!(lines, "$(indent)GC.@preserve $preserve_list begin")
            push!(lines, "$(indent)    return $call_expr")
            push!(lines, "$(indent)end")
            return join(lines, "\n")
        end

        # LTO eligibility: safe for primitive/pointer/small-POD structs (filtered earlier by is_ccall_safe),
        # non-virtual, no Cstring anywhere (llvmcall won't auto-convert String→Cstring like ccall does),
        # and NOT returning a struct by value (Base.llvmcall doesn't handle the sret ABI).
        lto_eligible = config.link.enable_lto &&
            !_is_blocking(mangled) &&
            !is_virtual &&
            !returns_known_struct &&
            julia_return_type != "Cstring" &&
            !any(t -> t == "Cstring", param_types)

        # Check for _UnsafeUnknown trap to prevent segfaults
        has_unknown_param = any(t -> t == "_UnsafeUnknown", param_types)
        # An `Any` return whose C type is an aggregate is a by-value struct
        # return the mapper could not NAME. `is_struct_return` above detects the
        # shape but assumes a nameable type; when there is none the emission
        # fell through to a plain ccall declaring `::Any`, and `Any` in a foreign
        # return position tells Julia the callee returned a `jl_value_t*`, so the
        # result is dereferenced as a Julia object — a segfault inside dispatch,
        # far from the call site.
        #
        # It cannot degrade to `Cvoid` either, which is what the guard's message
        # suggests for the enum case: a MEMORY-class aggregate is returned
        # through a hidden sret pointer, so dropping the value leaves the ABI
        # wrong rather than merely lossy.
        #
        # llamacpp is the live case — `format[abi:cxx11]` returns
        # `std::basic_string`, which cf09702 correctly drops from
        # `struct_definitions` as an STL type, so nothing can name it. The
        # wrapper shipped that `::Any` ccall for as long as the function has
        # existed; `_assert_no_any_ccall_return` is what finally refused it.
        #
        # Refusing at the CALL SITE is what `_UnsafeUnknown` already does for
        # unmappable parameters: the module still loads and every other function
        # works, and this one explains itself if anybody calls it.
        is_unnameable_agg_return = is_struct_return &&
            !(c_return_type in struct_types) &&
            !haskey(julia_to_cpp_struct, julia_return_type)

        is_unknown_return = julia_return_type == "_UnsafeUnknown" ||
                            is_unnameable_agg_return

        x87 = _x87_crossings(func)
        # A parameter the type map has no Julia type for is still `Any` here,
        # and a ccall declaring it would cost the whole wrapper
        # (`_unmapped_crossings`, as in the C generator).
        unmapped = _unmapped_crossings(params, param_types)
        if !isempty(x87)
            doc_comment = _refused_doc(doc_comment, _x87_reason(x87))
            unheld_float_refusals[julia_name] = ["long double"]
            func_def = """
            $doc_comment
            function $julia_name($param_sig)
            $(_x87_trap_body(julia_name, x87))end

            """
        elseif !isempty(unmapped)
            func_def = """
            $doc_comment
            function $julia_name($param_sig)
            $(_unmapped_trap_body(julia_name, unmapped))end

            """
        elseif has_unknown_param || is_unknown_return
            func_def = """
            $doc_comment
            function $julia_name($param_sig)
                Base.error(\"\"\"
                FFI Safety Trap: Cannot call function '$julia_name'.
                One or more types could not be mapped to Julia safely:
                Return type: $julia_return_type (C++: $c_return_type)
                Parameter types: $(join(param_types, ", "))

                To fix this, map the type under [types.custom] in replibuild.toml
                (for example MyHandle = "Ptr{Cvoid}"), then build and wrap again.
                Calling this function would have caused a segmentation fault.
                \"\"\")
            end

            """
        elseif is_virtual
            requires_jit = true
            
            # Sanitize return type if needed
            safe_c_ret = c_return_type
            if occursin(r"[<>]", safe_c_ret)
                 safe_c_ret = _sanitize_cpp_type_name(safe_c_ret)
            end
            ret_type_sig = (julia_return_type == "Any" || julia_return_type == "Cstring") ? safe_c_ret : julia_return_type
            
            if config.compile.aot_thunks
                # AOT-based virtual dispatch wrapper
                # We call the statically generated MLIR thunk which natively handles the vtable math
                thunk_sym = ":thunk_$(mangled)"
                
                func_def = """
                $doc_comment
                function $julia_name($param_sig)::$ret_type_sig
                $conversion_code    return ccall(($thunk_sym, THUNKS_LIBRARY_PATH), $ret_type_sig, $ccall_types, $ccall_args)
                end

                """
            else
                # JIT-based virtual dispatch wrapper
                cls_name = get(func, "class", "")
                
                func_def = """
                $doc_comment
                function $julia_name($param_sig)::$ret_type_sig
                    # Get thunk for virtual dispatch (JIT compiled on-demand)
                    thunk_ptr = RepliBuild.JITManager.get_jit_thunk("$cls_name", "$func_name")
                    
                    # Call thunk
                $conversion_code    return ccall(thunk_ptr, $ret_type_sig, $ccall_types, $ccall_args)
                end

                """
            end
        elseif is_struct_return
            # Struct-valued return - Julia uses the struct type directly
            # ccall will handle struct returns automatically if the Julia type matches
            
            # Sanitize C return type if it contains template chars (Box<int> -> Box_int)
            safe_c_ret = c_return_type
            if occursin(r"[<>]", safe_c_ret)
                 safe_c_ret = _sanitize_cpp_type_name(safe_c_ret)
            end

            if lto_eligible
                llvmcall_body = _build_llvmcall_expr(safe_c_ret)
                func_def = """
                $doc_comment
                function $julia_name($param_sig)::$safe_c_ret
                $conversion_code    if !isempty(LTO_IR)
                $llvmcall_body
                    else
                        return ccall((:$mangled, LIBRARY_PATH), $safe_c_ret, $ccall_types, $ccall_args)
                    end
                end

                """
            else
                func_def = """
                $doc_comment
                function $julia_name($param_sig)::$safe_c_ret
                $conversion_code    return ccall((:$mangled, LIBRARY_PATH), $safe_c_ret, $ccall_types, $ccall_args)
                end

                """
            end
        elseif haskey(func, "counted")
            # A pointer with its length in a parameter (`[wrap.lengths]`).
            counted = _counted_plan(func, param_sig_parts, param_names, this_injected ? 1 : 0, julia_return_type,
                                    get(config.wrap.cstring_owned, func_name, ""))
            _ct_call = "ccall((:$mangled, LIBRARY_PATH), $julia_return_type, $ccall_types, $ccall_args)"
            func_def = _counted_wrapper_pair(julia_name, param_sig, counted, doc_comment, "$conversion_code    ", _ct_call,
                _within_call(_ct_call, _pointer_arguments(ccall_param_names, param_types, counted), String[]))
            push!(exports, "$(julia_name)_ptr")
        elseif julia_return_type == "Cstring"
            # Cstring return: NULL → nothing, else copy to String; owned buffers
            # ([wrap.cstring_owned]) freed through the library's deallocator.
            # Raw `_ptr` variant emitted alongside. Shared with the MLIR-dispatch
            # branch above and with the C generator — see _cstring_wrapper_pair.
            cstring_free_sym = get(config.wrap.cstring_owned, func_name, "")
            _cs_call = "ccall((:$mangled, LIBRARY_PATH), Cstring, $ccall_types, $ccall_args)"
            # The characters may be a string argument's: read inside the call
            # (`_text_arguments`).
            _cs_within = _within_call(_cs_call, _text_arguments(ccall_param_names, param_types), String[])
            func_def = _cstring_wrapper_pair(julia_name, param_sig,
                "$conversion_code    ptr = $_cs_call",
                "$conversion_code    return $_cs_call",
                cstring_free_sym; doc_comment=doc_comment, head="$conversion_code    ", within=_cs_within)
            push!(exports, "$(julia_name)_ptr")
        elseif !isempty(conversion_code)
            # Has parameter conversions
            if lto_eligible
                llvmcall_body = _build_llvmcall_expr(julia_return_type)
                func_def = """
                $doc_comment
                function $julia_name($param_sig)::$julia_return_type
                $conversion_code    if !isempty(LTO_IR)
                $llvmcall_body
                    else
                        return ccall((:$mangled, LIBRARY_PATH), $julia_return_type, $ccall_types, $ccall_args)
                    end
                end

                """
            else
                func_def = """
                $doc_comment
                function $julia_name($param_sig)::$julia_return_type
                $conversion_code    return ccall((:$mangled, LIBRARY_PATH), $julia_return_type, $ccall_types, $ccall_args)
                end

                """
            end
        else
            # Standard wrapper - no conversions needed
            if lto_eligible
                llvmcall_body = _build_llvmcall_expr(julia_return_type)
                func_def = """
                $doc_comment
                function $julia_name($param_sig)::$julia_return_type
                    if !isempty(LTO_IR)
                $llvmcall_body
                    else
                        return ccall((:$mangled, LIBRARY_PATH), $julia_return_type, $ccall_types, $ccall_args)
                    end
                end

                """
            else
                func_def = """
                $doc_comment
                function $julia_name($param_sig)::$julia_return_type
                    ccall((:$mangled, LIBRARY_PATH), $julia_return_type, $ccall_types, $ccall_args)
                end

                """
            end
        end

        isempty(own_views) || (func_def = _with_view_note(func_def, julia_name,
            _text_view_returned(String(get(func["return_type"], "c_type", "void")), _ct_of(func["return_type"]))))
        push!(func_chunks, func_def)
        push!(exports, julia_name)

        # Generate safe wrapper if return type is a managed struct. Not for a
        # return typed from its declaration alone: `GetIO()` hands back memory
        # the context owns, and a finalizer on it frees what imgui still uses.
        if !newly_typed_return && !haskey(func, "counted")
            safe = _managed_safe_wrapper(julia_name, param_sig, param_names, julia_return_type,
                                         deleters, idiomatic_classes)
            safe === nothing || (push!(func_chunks, safe[1]); push!(exports, safe[2]))
        end

        # Generate convenience wrappers for ergonomic APIs
        # One type: const primitive array pointers -> accept Vector directly with GC.@preserve
        #
        # Deliberately NOT emitted: struct-by-value overloads for Ptr{Struct} params
        # (f(x::MyStruct) passing Ref(local copy) to the ccall). A function taking
        # T* may free, mutate-and-retain, or store that pointer; handing it a pointer
        # into a temporary Julia-owned copy is undefined behavior for every such
        # function (crash-proven on the C side: cJSON_Delete(::cJSON) → glibc
        # double-free abort). Ownership is not recoverable from DWARF, so no name
        # heuristic can gate this safely. The base wrapper's ::Any params already
        # accept Ref(x)/pointers.

        has_array_ptr_params = false
        array_ptr_indices = Int[]
        convenience_param_types = String[]
        convenience_param_names = String[]

        for (i, (ptype, pname)) in enumerate(zip(param_types, param_names))
            # Non-C-prefixed pointer types (struct pointers, Ptr{Int32}-style aliases)
            # pass through unchanged (no by-value overload — see note above); this arm
            # also keeps them out of the array-pointer heuristic below.
            if startswith(ptype, "Ptr{") && !startswith(ptype, "Ptr{C") && ptype != "Ptr{Cvoid}"
                push!(convenience_param_types, ptype)
                push!(convenience_param_names, pname)
            # Check if this is Ptr{Cdouble}, Ptr{Cfloat}, Ptr{Cint}, etc. (array pointers)
            # These benefit from Vector{T} wrapper with automatic GC.@preserve
            elseif ptype in ["Ptr{Cdouble}", "Ptr{Cfloat}", "Ptr{Cint}", "Ptr{Cuint}",
                             "Ptr{Int32}", "Ptr{Int64}", "Ptr{UInt32}", "Ptr{UInt64}",
                             "Ptr{Float32}", "Ptr{Float64}"]
                # Check if parameter name suggests it's an input array (not output)
                # Common patterns: x, y, data, array, vector, signal, values, input, src
                pname_lower = lowercase(pname)
                is_likely_input = any(pattern -> contains(pname_lower, pattern),
                    ["x", "y", "data", "array", "vec", "signal", "value", "input", "src", "coef"])

                # Also check if it's NOT likely an output
                is_likely_output = any(pattern -> contains(pname_lower, pattern),
                    ["out", "result", "dest", "dst", "buffer"])

                if is_likely_input && !is_likely_output
                    has_array_ptr_params = true
                    push!(array_ptr_indices, i)
                    # Convert Ptr{Cdouble} -> Vector{Float64}, etc.
                    elem_type = replace(ptype, "Ptr{" => "", "}" => "")
                    julia_vec_type = if elem_type == "Cdouble"
                        "Vector{Float64}"
                    elseif elem_type == "Cfloat"
                        "Vector{Float32}"
                    elseif elem_type in ["Cint", "Int32"]
                        "Vector{Int32}"
                    elseif elem_type in ["Cuint", "UInt32"]
                        "Vector{UInt32}"
                    elseif elem_type == "Int64"
                        "Vector{Int64}"
                    elseif elem_type == "UInt64"
                        "Vector{UInt64}"
                    elseif elem_type == "Float64"
                        "Vector{Float64}"
                    elseif elem_type == "Float32"
                        "Vector{Float32}"
                    else
                        ptype  # Fallback to pointer type
                    end
                    push!(convenience_param_types, julia_vec_type)
                    push!(convenience_param_names, pname)
                else
                    push!(convenience_param_types, ptype)
                    push!(convenience_param_names, pname)
                end
            else
                push!(convenience_param_types, ptype)
                push!(convenience_param_names, pname)
            end
        end

        # Generate convenience wrapper if we have array pointer parameters
        if has_array_ptr_params && !haskey(func, "counted")
            convenience_sig = join(["$pname::$ptype" for (pname, ptype) in zip(convenience_param_names, convenience_param_types)], ", ")

            # Resolve the return type the same way the base wrapper does. For a
            # struct-valued return, julia_return_type is the "Any" sentinel — using
            # it as the ccall return type makes Julia treat the returned struct as a
            # boxed object pointer and segfault. Mirror the base wrapper's safe_c_ret.
            convenience_ret_type = julia_return_type
            if is_struct_return
                convenience_ret_type = occursin(r"[<>]", c_return_type) ?
                    _sanitize_cpp_type_name(c_return_type) : c_return_type
            end

            # Build the ccall arguments
            convenience_ccall_args = String[]
            for (i, pname) in enumerate(param_names)
                if i in array_ptr_indices
                    # Array parameter: use pointer()
                    push!(convenience_ccall_args, "pointer($pname)")
                else
                    # Regular parameter: pass as-is
                    push!(convenience_ccall_args, pname)
                end
            end
            convenience_ccall = join(convenience_ccall_args, ", ")

            # The vectors backing pointer() must stay rooted across the call
            preserve_vars = join([param_names[i] for i in array_ptr_indices], " ")

            if julia_return_type == "Cstring"
                # Match the base wrapper's Cstring policy (NULL → nothing,
                # String copy, [wrap.cstring_owned] free)
                convenience_func = """
                # Convenience wrapper - accepts arrays directly with automatic GC preservation
                function $julia_name($convenience_sig)::Union{String,Nothing}
                    ptr = GC.@preserve $preserve_vars begin
                        ccall((:$mangled, LIBRARY_PATH), Cstring, $ccall_types, $convenience_ccall)
                    end
                $(_cstring_policy_lines(get(config.wrap.cstring_owned, func_name, "")))
                end

                """
            else
                convenience_func = """
                # Convenience wrapper - accepts arrays directly with automatic GC preservation
                function $julia_name($convenience_sig)::$convenience_ret_type
                    return GC.@preserve $preserve_vars begin
                        ccall((:$mangled, LIBRARY_PATH), $convenience_ret_type, $ccall_types, $convenience_ccall)
                    end
                end

                """
            end

            push!(func_chunks, convenience_func)
        end
    end
    isempty(static_virtuals) ||
        println("  wrap: $(length(static_virtuals)) virtual member function(s) are called by symbol, not through the ",
                "object's vtable (a record by value, and the build compiled no function making the virtual call: ",
                "a class template's member, a class no header declares, a call that did not compile, or metadata ",
                "to rebuild), so an override in the object's class does not run: ",
                join(first(sort!(static_virtuals), 6), ", "), length(static_virtuals) > 6 ? ", …" : "")
    # A `std::string` made from Julia text that lasts (`StdStrings.StdString`),
    # one maker per string type a parameter names, in key order.
    for key in sort!(collect(keys(string_makers)))
        push!(func_chunks, _string_maker_chunk(string_makers[key], key))
    end
    # ...and of each other type of text (`_text_makers`).
    append!(func_chunks, _text_maker_chunk.(text_makers))
    # ...and a standard stream that lasts, where a parameter takes one.
    append!(func_chunks, _stream_maker_chunks(stream_plans, stream_positions, stream_makers))
    isempty(kept_string_functions) ||
        println("  wrap: $(length(kept_string_functions)) function(s) keep a reference to the std::string they ",
                "are given (C++ deletes the overload for a temporary), and take no Julia string there: ",
                join(first(sort!(collect(kept_string_functions)), 6), ", "),
                length(kept_string_functions) > 6 ? ", …" : "")
    isempty(view_kept_functions) ||
        println("  wrap: $(length(view_kept_functions)) function(s) make a view of characters over the string they are given, and take ",
                "no Julia string there (a String becomes a copy that ends with the call): ",
                join(first(sort!(collect(view_kept_functions)), 6), ", "),
                length(view_kept_functions) > 6 ? ", …" : "")
    isempty(vtable_refusals) ||
        println("  wrap: $(length(vtable_refusals)) pure virtual member function(s) are refusals (a record by value: ",
                "a call through the vtable carries scalars and pointers only): ",
                join(first(sort!(vtable_refusals), 6), ", "), length(vtable_refusals) > 6 ? ", …" : "")

    # =================================================================
    # STL CONTAINER FACTORY FUNCTIONS
    # =================================================================
    stl_methods = get(metadata, "stl_methods", Dict())
    if !isempty(stl_methods)
        requires_jit = true
        push!(func_chunks, """

        # =============================================================================
        # STL Container Factories
        # =============================================================================

        """)

        # Sorted: `stl_methods` comes back from compilation_metadata.json, and a
        # Dict's iteration order follows the key order of the file it was read
        # from, which differs between JSON majors. Same for every metadata-derived
        # collection below that orders emitted code or the export list.
        for container_type in sort!(collect(keys(stl_methods)))
            methods = stl_methods[container_type]
            # Build thunks dict for this container
            thunks_entries = String[]
            for m in methods
                method_name = get(m, "method", "")
                mangled_name = get(m, "mangled", "")
                if !isempty(method_name) && !isempty(mangled_name)
                    push!(thunks_entries, "\"$method_name\" => \"$mangled_name\"")
                end
            end
            thunks_dict_str = "Dict{String,String}(" * join(thunks_entries, ", ") * ")"

            # Get container byte_size from DWARF struct_definitions
            byte_size = get_stl_container_size(container_type)
            if byte_size == 0
                byte_size = 24  # fallback default
            end
            # Try to get exact size from DWARF if available
            # DWARF keys may lack std:: prefix and include allocator args
            container_short = replace(container_type, "std::" => "")
            for sname in sort!(collect(keys(dwarf_structs)))
                sinfo = dwarf_structs[sname]
                if contains(sname, container_type) || contains(sname, container_short) || _normalize_stl_for_dwarf(sname) == container_type
                    bs_str = get(sinfo, "byte_size", "")
                    if !isempty(bs_str)
                        byte_size = bs_str isa Integer ? bs_str : (startswith(bs_str, "0x") ? parse(Int, bs_str[3:end], base=16) : parse(Int, bs_str))
                    end
                    break
                end
            end

            # Generate sanitized factory name
            safe_name = replace(replace(replace(_with_renamed_types(container_type), "::" => "_"), "<" => "_"), ">" => "")
            safe_name = replace(replace(safe_name, " " => ""), "," => "_")

            # Determine element type for CppVector. The element is read from
            # the compiler's spelling of the container when the table recorded
            # one (`container`: `std::vector<Clipper2Lib::Point<long>>` for an
            # entry written with the typedef `Point64`), and a record element
            # is the struct this module emitted for it (`Point_long`), which
            # `CppVector{T}` reads with `unsafe_load(Ptr{T})`. An element with
            # no Julia layout gets no factory: `CppVector{_UnsafeUnknown}` would
            # read garbage, so the entry is named instead.
            if startswith(container_type, "std::vector<")
                canonical = String(get(first(methods), "container", container_type))
                elem_match = match(r"^std::vector<(.+)>$", canonical)
                elem_match === nothing && (elem_match = match(r"^std::vector<(.+)>$", container_type))
                if !isnothing(elem_match)
                    elem_cpp = String(strip(elem_match.captures[1]))
                    # `std::vector<bool>` is the bit-packed specialization: its
                    # `operator[]` returns a proxy object and `push_back` takes
                    # a `bool` by value, where a `CppVector` reads and writes
                    # elements through a pointer. Made as one, `push!` stored
                    # wrong bits and indexing read the proxy as an address.
                    if _is_bool_vector_element(elem_cpp)
                        @warn "STL: no CppVector factory for $(repr(container_type)): `std::vector<bool>` is " *
                              "bit-packed, and its members take and return bits where a CppVector reads " *
                              "and writes elements through a pointer"
                        continue
                    end
                    elem_julia = _stl_vector_element_type(elem_cpp, defined_struct_names,
                                                          t -> _normalize_stl_elem_type(infer_julia_type(registry, t; context="STL factory element type")))
                    if elem_julia === nothing
                        @warn "STL: no CppVector factory for $(repr(container_type)): its element type " *
                              "$(repr(elem_cpp)) has no Julia layout in this wrapper"
                        continue
                    end

                    factory_name = "create_$(safe_name)"
                    push!(exports, factory_name)

                    push!(func_chunks, """
                    const _THUNKS_$(uppercase(safe_name)) = $thunks_dict_str

                    \"\"\"
                        $factory_name() -> CppVector{$elem_julia}

                    Create a new `$container_type` and return a Julia `CppVector{$elem_julia}` wrapper.
                    \"\"\"
                    function $factory_name()
                        buf = Libc.malloc($byte_size)
                        # Zero-initialize
                        ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), buf, 0, $byte_size)
                        # Call C++ constructor
                        ctor = get(_THUNKS_$(uppercase(safe_name)), "constructor", "")
                        if !isempty(ctor)
                            RepliBuild.JITManager.invoke("_mlir_ciface_\$(ctor)_thunk", buf)
                        end
                        return RepliBuild.STLWrappers.CppVector{$elem_julia}(buf, true, _THUNKS_$(uppercase(safe_name)); byte_size=$byte_size)
                    end

                    """)
                end
            elseif startswith(container_type, "std::basic_string") || container_type == "std::string"
                factory_name = "create_$(safe_name)"
                push!(exports, factory_name)

                push!(func_chunks, """
                    const _THUNKS_$(uppercase(safe_name)) = $thunks_dict_str

                    \"\"\"
                        $factory_name() -> CppString

                    Create a new `$container_type` and return a Julia `CppString` wrapper.
                    \"\"\"
                    function $factory_name()
                        buf = Libc.malloc($byte_size)
                        ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), buf, 0, $byte_size)
                        ctor = get(_THUNKS_$(uppercase(safe_name)), "constructor", "")
                        if !isempty(ctor)
                            RepliBuild.JITManager.invoke("_mlir_ciface_\$(ctor)_thunk", buf)
                        end
                        return RepliBuild.STLWrappers.CppString(buf, true, _THUNKS_$(uppercase(safe_name)); byte_size=$byte_size)
                    end

                """)

            elseif startswith(container_type, "std::map<") || startswith(container_type, "std::unordered_map<")
                # Extract K, V from "std::map<K, V>" or "std::unordered_map<K, V>"
                tmpl_start = findfirst('<', container_type)
                tmpl_end = findlast('>', container_type)
                if !isnothing(tmpl_start) && !isnothing(tmpl_end)
                    inner = container_type[tmpl_start+1:tmpl_end-1]
                    parts = _split_template_args(inner)
                    if length(parts) >= 2
                        key_cpp = String(strip(parts[1]))
                        val_cpp = String(strip(parts[2]))
                        key_julia = infer_julia_type(registry, key_cpp; context="STL map key type")
                        val_julia = infer_julia_type(registry, val_cpp; context="STL map value type")

                        # Normalize to ccall-compatible types
                        key_julia = _normalize_stl_elem_type(key_julia)
                        val_julia = _normalize_stl_elem_type(val_julia)

                        factory_name = "create_$(safe_name)"
                        push!(exports, factory_name)

                        push!(func_chunks, """
                    const _THUNKS_$(uppercase(safe_name)) = $thunks_dict_str

                    \"\"\"
                        $factory_name() -> CppMap{$key_julia,$val_julia}

                    Create a new `$container_type` and return a Julia `CppMap{$key_julia,$val_julia}` wrapper.
                    \"\"\"
                    function $factory_name()
                        buf = Libc.malloc($byte_size)
                        ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), buf, 0, $byte_size)
                        ctor = get(_THUNKS_$(uppercase(safe_name)), "constructor", "")
                        if !isempty(ctor)
                            RepliBuild.JITManager.invoke("_mlir_ciface_\$(ctor)_thunk", buf)
                        end
                        return RepliBuild.STLWrappers.CppMap{$key_julia,$val_julia}(buf, true, _THUNKS_$(uppercase(safe_name)); byte_size=$byte_size)
                    end

                        """)
                    end
                end
            end
        end
    end

    # Export statement (unique to handle overloaded functions)
    # Include enum types, enum values, struct types, and functions
    # RepliBuild's own functions (`_rb_…`) are the wrapper's, not the library's
    # API, and are left out HERE, before the enum position below is taken:
    # filtered after it, they shifted the position (ROOT's Hist, 1,037 of
    # them: an index past the end; elsewhere enums exported out of place).
    all_exports = String[n for n in exports if !startswith(n, "_rb_")]
    # ...nor the class's own version of a virtual function (`<f>_base`).
    let own = _override_base_names(override_classes)
        isempty(own) || filter!(n -> !(replace(n, r"_(?:ptr|held|struct)$" => "") in own || n in own), all_exports)
    end

    # Enum types and enumerators go here, in `sort!(collect(enum_types))`
    # order, but are spliced in below once `_render_enum_chunks` has settled
    # each enumerator's final name: the export list must carry the spelling
    # the `@enum` binds (`_enumerator_julia_name`), and that is decided against
    # the rest of the module. Pushing the raw DWARF name here exported
    # `bool_` for an enumerator bound as `bool`.
    enum_exports_at = length(all_exports) + 1

    # Add struct types (filter internal/compiler types)
    for struct_name in sort!(collect(struct_types))
        if !(struct_name in enum_names)
            if _stl_internal(struct_name)
                continue
            end
            # Sanitize struct name for export
            julia_struct_name = _sanitize_cpp_type_name(struct_name)
            julia_struct_name = replace(julia_struct_name, "*" => "Ptr")
            julia_struct_name = replace(julia_struct_name, "&" => "Ref")
            julia_struct_name = replace(julia_struct_name, r"[^a-zA-Z0-9_]" => "_")
            # Skip internal/compiler types
            if julia_struct_name in _INTERNAL_TYPE_BLOCKLIST || struct_name in _INTERNAL_TYPE_BLOCKLIST
                continue
            end
            push!(all_exports, julia_struct_name)
        end
    end

    # The bulk setter, once, only if some struct actually got a `setproperty`.
    # Skipped outright if the library already owns the name: our definition
    # takes no type-annotated argument, so it would not merely add a method —
    # it would shadow the library's own `setproperties` for every call. The
    # per-struct `setproperty` methods are safe either way (they dispatch on a
    # concrete blob type, and `_dedup_method_chunks` settles exact collisions).
    field_setters_emitted && push!(struct_chunks, _field_setter_helpers_chunk())
    if blob_setters_emitted
        if !("setproperties" in all_exports)
            push!(struct_chunks, _blob_setproperties_chunk())
            push!(all_exports, "setproperties")
        else
            @warn "wrap: the library exports `setproperties`; skipping the generated " *
                  "bulk field setter. Use `setproperty(x, :field, v)` per field."
        end
        "setproperty" in all_exports || push!(all_exports, "setproperty")
    end

    # NOTE: `export_statement` is built AFTER `_dedup_method_chunks` below, not
    # here — it is filtered against the definitions that actually ship, and
    # dedup runs between this point and the final join.

    # Footer
    footer = """

    end # module $module_name
    """

    # Unbuffer C stdout so printf output is visible in the REPL. Must run in
    # __init__, not the module body: top-level side effects execute during
    # PRECOMPILATION and never re-run at load time in a precompiled package.
    # Pre-load [ingest] extra_link_libs. Must precede every dlopen below,
    # so it is spliced at the TOP of each __init__ variant, not appended
    # with the other snippets.
    _preload_snippet = _extra_link_libs_snippet(config) * _link_dir_preload_snippet(config)

    # `stdout` is an exported data symbol in glibc, and is NOT a symbol at all on
    # Windows: the UCRT declares it as a macro over `__acrt_iob_func(1)`. So
    # `cglobal(:stdout, …)` throws "could not load symbol" there — and because
    # this runs inside `__init__`, it took the entire generated module down with
    # it, turning a cosmetic buffering tweak into "the wrapper cannot be loaded".
    #
    # The branch is emitted as `@static if` rather than resolved here, so the
    # decision belongs to the machine that LOADS the wrapper, not the one that
    # generated it. And the whole thing is best-effort: a module that could not
    # unbuffer someone else's stdout is still a working module.
    # (Kept byte-identical to the C generator's copy in GeneratorC.jl — if you
    # change one, change both.)
    _setvbuf_snippet = """
            # Unbuffer C stdout so printf output appears immediately in the REPL
            try
                c_stdout = @static if Sys.iswindows()
                    ccall(:__acrt_iob_func, Ptr{Cvoid}, (Cuint,), 1)
                else
                    unsafe_load(cglobal(:stdout, Ptr{Cvoid}))
                end
                if c_stdout != C_NULL
                    ccall(:setvbuf, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Cint, Csize_t), c_stdout, C_NULL, 2, 0)
                end
            catch e
                @debug "could not unbuffer the C runtime's stdout" exception=e
            end"""

    # Generate initialization block. `__init__` is written from its steps at
    # one indentation (`_init_function`); a template would leave each
    # interpolated snippet at its own column.
    _identity_snippet = "_check_build_identity()" * _imports_init
    init_block = if config.compile.aot_thunks
        """
        # Library handles for manual management if needed
        const LIB_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)
        const THUNKS_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)

        """ * _init_function([
            _preload_snippet,
            """
            # Load main library explicitly to ensure symbols are available
            LIB_HANDLE[] = Libdl.dlopen(LIBRARY_PATH, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)

            # Load AOT thunks library if it was successfully generated
            if !isempty(THUNKS_LIBRARY_PATH) && isfile(THUNKS_LIBRARY_PATH)
                # Not a bare `dlopen`: the thunks import `jlcs_catch_current_exception`
                # from libJLCS, which has to be the same copy `MLIRNative` ccalls and
                # is on no loader search path on PE. See `open_thunks_library`.
                THUNKS_HANDLE[] = RepliBuild.JITManager.open_thunks_library(THUNKS_LIBRARY_PATH)
            elseif $requires_jit
                @warn "AOT Thunks library not found, but advanced FFI features are required. These features will fail at runtime."
            end

            # Resolve every thunk address once, here, so no call site pays for a
            # lookup. A miss is collected rather than raised: a stale thunks .so
            # is usually missing a set of symbols, and the whole set named at
            # load beats the first one raised at some later call. Functions whose
            # thunk did resolve keep working; calling one whose thunk did not
            # raises with a pointer back to this warning.
            let _missing = String[]
                for (_slot, _sym) in _THUNK_SLOTS
                    RepliBuild.JITManager.resolve_thunk!(_slot, THUNKS_HANDLE[], _sym, _missing)
                end
                RepliBuild.JITManager.warn_missing_thunks(_missing, THUNKS_LIBRARY_PATH)
            end

            """ * _identity_snippet,
            _setvbuf_snippet]) * "\n"
    else
        if requires_jit
            _init_function([
                _preload_snippet,
                """
                # Initialize this library's JIT engine (one engine per binary)
                RepliBuild.JITManager.initialize_global_jit(LIBRARY_PATH)
                """,
                _identity_snippet,
                _setvbuf_snippet]) * "\n"
        else
            """
            # Library handle for manual management if needed
            const LIB_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)

            """ * _init_function([
                _preload_snippet,
                """
                # Load library explicitly to ensure symbols are available
                LIB_HANDLE[] = Libdl.dlopen(LIBRARY_PATH, Libdl.RTLD_LAZY | Libdl.RTLD_GLOBAL)
                """,
                _identity_snippet,
                _setvbuf_snippet]) * "\n"
        end
    end

    # Colliding definitions (dtor D1/D2 pairs, overloads collapsing to the
    # same ::Any signature) must not survive into the module — method
    # overwriting is a hard error under package precompilation. Keep the
    # last definition per dispatch signature (include()-identical semantics).
    # Before it, `operator()`/`[]`/`,` get their old shared name back beside
    # their own, deduplicated as it always was (`_operator_legacy_aliases`).
    _check_counted_overloads(func_chunks)
    (func_chunks, _legacy_operator_names) = _operator_legacy_aliases(func_chunks)
    # Only ever appended to from the enum position on, so it stays valid.
    append!(all_exports, filter(n -> !startswith(n, "_rb_"), _legacy_operator_names))
    # A function whose own underscores were kept still answers to the name it
    # shared, where that is not ambiguous (`_underscore_legacy_aliases`).
    (func_chunks, _legacy_names, _legacy_pairs) = _underscore_legacy_aliases(func_chunks)
    append!(all_exports, filter(n -> !startswith(n, "_rb_"), _legacy_names))
    # Inside the dedup, members of different classes whose objects the
    # prediction could not tell apart are refused first (`refuse`); then
    # different C++ names under one Julia name are decided
    # (`_refuse_shared_names!`); then, of the chunks left, two C++
    # functions that read an argument as different types are never one method:
    # neither is bound there (`_crossings_differ`). A forwarder names no symbol
    # and is never asked.
    let ids = _crossing_identities(functions, struct_types, _ccall_param_type),
        spelled = Dict{String,String}(String(get(f, "mangled", "")) => String(get(f, "demangled", "")) for f in functions)
        describe = s -> (d = get(spelled, s, ""); isempty(d) ? s : d)
        func_chunks = _dedup_method_chunks(func_chunks;
            distinct = (a, b) -> haskey(ids, a) && haskey(ids, b) && _crossings_differ(ids[a], ids[b]),
            describe, refuse = receiver_refused)
        # What two overloads told apart by their containers' Julia values
        # both take still calls neither.
        append!(func_chunks, _container_overlap_stubs(func_chunks, describe; kinds = argument_kinds))
    end
    _drop_shadowed_member_accessors!(struct_chunks, bits_member_chunks, func_chunks)
    _drop_shadowed_union_accessors!(union_accessor_chunks, added_union_accessors, func_chunks)
    union_accessor_defs = _split_wide_readers(join(union_accessor_chunks))
    # Where a `const char*` overload and a `std::string` overload differ only
    # at one position, a Julia string goes to the `std::string` one there,
    # read off the final text (`_string_beside_char_pointer`).
    let changed = _string_beside_char_pointer([struct_chunks, func_chunks])
        isempty(changed) ||
            println("  wrap: $(length(changed)) overload(s) taking const char* take no Julia string where an ",
                    "overload of the same name takes std::string at that position and is otherwise the same: ",
                    "a string goes to the std::string one (a Cstring or a byte vector still reaches const char*): ",
                    join(unique(first.(changed)), ", "))
    end

    # A string object Julia holds goes to the `std::string&` overload beside a
    # `const std::string&` one (`_string_object_twins!`).
    let twins = _string_object_twins!(func_chunks)
        isempty(twins) ||
            println("  wrap: $(length(twins)) function(s) have a std::string& overload beside a const std::string& one: ",
                    "a string object (`std_string(text)`) goes to the first, as in C++, and a Julia string to the second: ",
                    join(first(twins, 8), ", "), length(twins) > 8 ? ", …" : "")
    end

    # Each section is joined ONCE and reused for both the export filter and the
    # file, so the list of names exported and the text defining them cannot be
    # built from different inputs — which is exactly how 102 undefined exports
    # reached the Hub (see `_export_statement`). Must stay below the dedup.
    _structs = _split_wide_readers(join(struct_chunks))
    _funcs   = join(func_chunks)

    # The thunk set is what the FINAL text calls. The loop recorded a thunk
    # for every Tier 2 chunk it emitted, and the dedup above dropped chunks;
    # a thunk no call site names would be compiled by the JIT for nothing,
    # and listed as bound by anything that reads the manifest
    # (`_thunks_named_in_text`).
    let named = _thunks_named_in_text(_structs * _funcs, aot_fptr_taken)
        filter!(m -> m in named, needed_function_thunks)
    end

    # Derived from the FINAL chunks: what dispatches how (C++ is Tier 2/3, so
    # this is a lookup table with no kernels), and the layout facts consumers
    # were re-parsing out of compilation_metadata.json. The enum section is
    # not text yet; its type names are known.
    (_tiers, _kernels) = _dispatch_facts(func_chunks; forwards = _legacy_pairs)
    _layout_names = setdiff(union(_defined_type_names(_structs), _pending_enum_type_names(enum_chunks)),
                            imported_jl_names)
    # A class-nested type also answers to the name its functions carry
    # (`_nested_type_aliases`), unless the module binds that name already.
    _alias_taken = union(Set{String}(keys(_toplevel_names(_structs * _funcs))), _pending_enum_type_names(enum_chunks),
                         imported_jl_names)
    _nested_aliases = _nested_type_aliases(dwarf_structs, _layout_names, _sanitize_cpp_type_name, _alias_taken)
    # A type that shared its bare name with another scope's keeps that name
    # where the old rule gave it to this one (`_shared_name_aliases`).
    _shared_aliases = _shared_name_aliases(dwarf_structs, _layout_names, _sanitize_cpp_type_name,
                                           union(_alias_taken, Set{String}(first.(_nested_aliases))))
    # ...and what is named after such a type: its `Managed` type, its upcasts.
    _derived_aliases = _legacy_derived_aliases(dwarf_structs, _sanitize_cpp_type_name, upcast_pairs,
                                               union(_alias_taken, Set{String}(first.(_nested_aliases)),
                                                     Set{String}(first.(_shared_aliases))))
    # What two types that differ only in underscores were called before
    # (`_underscore_type_aliases`).
    _moved_aliases = _underscore_type_aliases(
        metadata, _layout_names,
        union(_alias_taken, first.(_nested_aliases), first.(_shared_aliases), first.(_derived_aliases),
              (String(first(m)) for c in enum_chunks if c isa _PendingEnum for m in c.members)), :cpp)
    # First, right after the structs: the records whose alignment Julia's placement
    # does not give, which the wrapper's own text (`T()`'s `Ref{T}()`) and every
    # caller then place through `RepliBuild.AlignedRecords` (`_over_aligned_chunk`).
    _definition_keys = @isdefined(best_dwarf_key) ? best_dwarf_key : Dict{String,String}()
    introspection = _over_aligned_chunk(over_aligned, _structs) *
                    _dispatch_tier_chunk(_tiers, _kernels) *
                    _layout_chunk(dwarf_structs, _layout_names, _sanitize_cpp_type_name;
                                  aliases = vcat(_nested_aliases, _shared_aliases, _moved_aliases),
                                  field_name = make_cpp_identifier,
                                  fields = _emitted_struct_fields(_structs),
                                  member_keys = blob_member_keys,
                                  member_type = m -> _member_definition_cpp(m, dwarf_structs, _definition_keys),
                                  sized = _sized_placeholders(_structs, placeholder_sizes)) *
                    _nested_type_alias_chunk(_nested_aliases) *
                    _shared_name_alias_chunk(vcat(_shared_aliases, _derived_aliases)) *
                    _underscore_type_alias_chunk(_moved_aliases)
    # A padded struct also takes its members alone (`_member_constructor_chunk`).
    introspection *= _member_constructor_chunk(_structs, struct_member_fields, _structs * _funcs)
    # One whose members are behind an anonymous union, too (`_scalar_constructor_chunk`).
    introspection *= _scalar_constructor_chunk(
        _structs, dwarf_structs, k -> (n = String(_sanitize_cpp_type_name(k)); get(_definition_keys, n, k) == k ? n : nothing),
        m -> _member_definition_cpp(m, dwarf_structs, _definition_keys), make_cpp_identifier, _structs * _funcs)
    # The records with a callback among their members: their docstrings say what
    # each is called with (`_callback_member_docs_chunk`). An owning factory type
    # stands for its class and has a docstring of its own.
    if generate_docs
        records = Tuple{String,String,Vector{Tuple{String,Any}}}[]
        documented = Set{String}()
        for key in sort!(String[String(k) for k in keys(dwarf_structs)])
            info = dwarf_structs[key]
            (info isa AbstractDict && !startswith(key, "__enum__") && _emits_type(key, info)) || continue
            jname = String(_sanitize_cpp_type_name(key))
            (jname in documented || haskey(idiomatic_classes, jname)) && continue
            @isdefined(best_dwarf_key) && get(best_dwarf_key, jname, key) != key && continue
            # As the struct loop named them, a base's members included.
            members = haskey(member_records, jname) ?
                Tuple{String,Any}[(String(m[1]), m[3]) for m in member_records[jname].members] :
                Tuple{String,Any}[(String(get(m, "name", "")), m) for m in get(info, "members", [])]
            any(m -> _is_callback_member(m[2]), members) || continue
            push!(documented, jname)
            push!(records, (jname, key, members))
        end
        introspection *= _callback_member_docs_chunk(records, _structs, metadata, registry, _callback_types; kind = "C++ type")
    end

    # Also derived from the FINAL text: the thunk-address slots the emitted call
    # sites read. Must stay below the dedup for the same reason the tier table
    # does — a chunk dropped for a colliding dispatch signature must not leave a
    # slot behind, and a slot a surviving chunk reads must exist.
    thunk_slots = config.compile.aot_thunks ?
        _aot_thunk_slot_chunk(_funcs, aot_fptr_taken) : ""
    # What the wrapper defines per `std::function` type the build described
    # (`_std_function_chunk`), after the structs: its section names their
    # placeholder types.
    for id in keys(function_plans)
        ownership_kinds[id] = function_plans[id].kind
    end
    function_section = _std_function_chunk(function_plans, placeholder_struct_names) *
                       _fixed_convert_chunk(_structs, dwarf_structs, _fixed_with_members(own_fixed, own_member_types, dwarf_structs),
                                            _value_struct) *
                       _complex_convert_chunk(_structs, dwarf_structs, _value_struct) *
                       _tuple_convert_chunk(_structs, values(tuple_plans))
    _report_std_functions(function_plans, function_refusals,
                          _std_function_shared_names(function_plans, placeholder_struct_names))
    if !isempty(text_member_structs)
        names = sort!(collect(keys(text_member_structs)))
        println("  wrap: $(length(names)) struct(s) have a std::string member read as a String from the object where ",
                "it is (`o.<member>`, `RepliBuild.member(p, :<member>)`): ",
                join(first(names, 8), ", "), length(names) > 8 ? ", …" : "")
    end
    # The members of the records emitted here that are read and written where the
    # object is (`_members_section`): their constants name shapes of their own
    # (`member_context`), which take no part in what is said of the calls.
    member_context = _ContainerContext(own_containers, own_parts, own_types, own_skipped, dwarf_structs, _value_struct, _enum_name,
                                       Dict{Int,Any}(), Dict{Int,Any}())
    _byte_records = @isdefined(jl_byte_records) ? jl_byte_records : Dict{String,Int}()
    _member_type_name(t) = (jn = String(_sanitize_cpp_type_name(String(t)));
                            haskey(emitted_enum_base, jn) || _value_struct(jn) || haskey(_byte_records, jn) ? jn : nothing)
    (member_section, member_kinds, members_not_read) =
        _members_section(member_records, own_member_types, member_context, record_abi;
                         own_fixed, tuple_of = c -> get(tuple_plans, something(OwnershipUnit.tuple_key(c), ""), nothing),
                         pointee_struct = _pointee_struct, resolve = _member_type_name,
                         class_name = t -> (jn = String(_sanitize_cpp_type_name(String(t)));
                                            (jn in defined_struct_names || jn in placeholder_struct_names) &&
                                                !haskey(emitted_enum_base, jn) ? jn : nothing))
    foreach(k -> ownership_kinds[k.id] = k, member_kinds)
    _report_members(member_section, members_not_read)
    # What `RepliBuild.elements` reads in place, and the makers of a container that
    # lasts (`_held_containers_section`), for the calls' containers and the members'.
    # (One a parameter points at too: a maker is how a caller has one to pass.)
    for f in functions, p in get(f, "parameters", Any[])
        key = JLCSIRGenerator.FunctionGen.pointed_container(String(get(p, "c_type", "")))
        key === nothing || _array_of(key)
    end
    held_plans = _held_container_plans(merge(array_plan_of, Dict{String,Any}(k => _in_place_plan(k, containers) for k in keys(container_refusals))),
                                       own_member_types, member_section, member_context)
    foreach(p -> foreach(k -> ownership_kinds[k.id] = k, _is_container(p) ? p.node.kinds : (p.kind,)), held_plans)
    (makers, shared_makers) = _container_makers(held_plans;
        scope_of = k -> get(get(record_abi, k, Dict{String,Any}()), "scope", nothing),
        taken = union(library_function_names, keys(_toplevel_names(_structs * introspection * _funcs))),
        struct_of = p -> (jn = String(_sanitize_cpp_type_name(p.key)); _value_struct(jn) &&
                          JLCSIRGenerator.FunctionGen._parse_num(get(get(dwarf_structs, p.key, Dict()), "byte_size", nothing)) == p.kind.size ? jn : nothing))
    held_section = _held_containers_section(held_plans, container_pointers, makers, shared_makers,
        p -> (jn = String(_sanitize_cpp_type_name(p.key)); jn in defined_struct_names || jn in placeholder_struct_names ? (jn,) : ()))
    _report_makers(makers, shared_makers)
    # An object Julia implements can be given to a smart pointer: those kinds too.
    override_smart = _override_smart_section(override_classes, own_types, ownership_kinds)
    # ...and the ownership kinds its call sites name (`_ownership_kind_chunk`),
    # then the arrays' constants, which name their kinds (`_array_shape_chunk`).
    # So do those of the lists of initial values (`_list_chunk`).
    # And those of every other container, which name both (`_container_chunk`).
    list_section = _list_chunk(_funcs, list_plans)
    container_section = _container_chunk(_funcs * list_section * member_section * held_section, merge(member_context.nodes, containers.nodes))
    array_section = _array_shape_chunk(_funcs * container_section * member_section * held_section, merge(member_context.arrays, array_plans, elem_view_plans))
    if occursin("_RB_CTR_", list_section)
        array_section *= container_section * list_section      # a list of pairs names a container
    else
        array_section *= list_section * container_section
    end
    text_section = _text_chunk(_funcs, text_plans)
    foreach(p -> p isa NamedTuple && (ownership_kinds[p.kind.id] = p.kind), values(text_plans))
    array_section *= text_section * _views_chunk(_funcs, values(views_plans))
    _report_texts(text_plans, text_refusals, own_not_texts, text_makers, _funcs)
    # (A member's text names its kind itself: `_member_form`.)
    thunk_slots *= _ownership_kind_chunk(_funcs * function_section * array_section * member_section * override_smart, ownership_kinds) * array_section
    thunk_slots *= _stream_kind_chunk(_funcs, stream_plans)
    # ...and what each smart pointer kind points at (`_pointee_chunk`), after the structs.
    function_section *= member_section * held_section
    function_section = _tuple_layout_chunk(_funcs * function_section, values(tuple_plans)) * function_section
    function_section *= _pointee_chunk(_funcs * container_section * override_smart, ownership_kinds, _pointee_struct)
    # ...and which it is made from (`_conversions_chunk`).
    function_section *= _conversions_chunk(_funcs, ownership_kinds, own_conversions)
    # ...and the classes whose virtual functions Julia can implement.
    function_section *= join(override_late) *
                        _override_section(override_classes, n -> (s = _pointee_struct(n); s === nothing ? nothing : s[1])) * override_smart
    _report_overrides(override_classes, override_skipped, _sanitize_cpp_type_name)
    # ...and where each class's part is in the objects of the classes derived
    # from it, for the references and upcast helpers the text has
    # (`_base_offset_chunk`), after every type it names.
    function_section *= _base_offset_chunk(_structs * _funcs, _ref_derived_all)
    # ...and the exception classes (`_exception_class_chunk`).
    function_section *= _exception_class_chunk(metadata, _layout_names, _sanitize_cpp_type_name)
    # ...and what each class is to C++ (`_class_table_chunk`).
    function_section *= _class_table_chunk(_classes_of(_structs))
    # An array taken as Julia's numbers whose returns stay the C++ object: said where there is one.
    for f in functions
        c = String(get(get(f, "return_type", Dict()), "c_type", ""))
        ap = _array_of(c)
        (ap isa NamedTuple && !_is_container(ap) && ap.given_only && _array_read(c) === nothing) &&
            (array_refusals[ap.key] = "C++ `$(ap.key)` takes a `$(ap.jtype)`, and one a function returns is not read into " *
             "one: the wrapper has no struct for its element type")
    end
    _report_arrays(array_plans, array_refusals, own_not_arrays, _funcs)
    _report_fixed(fixed_plans, fixed_refusals, own_not_fixed,
                  _unanswered_fixed(functions, own_fixed, own_skipped, Set{String}(String(get(n, "key", "")) for n in own_not_fixed if n isa AbstractDict)))
    _report_tuples(tuple_plans, own_not_tuples)
    _report_lists(list_plans, list_refusals, own_not_lists, _funcs)
    _report_elem_views(elem_view_plans, elem_view_refusals, own_not_elem_views, _funcs)
    isempty(own_views) || _report_text_views(_funcs)
    _report_streams(stream_positions, stream_refusals, own_not_streams, stream_constructors)
    _report_containers(containers.nodes, container_refusals, own_not_containers, container_returns, _funcs)
    _report_unheld_floats(unheld_float_refusals, _funcs)
    # What the wrapper could not hold, said once at wrap as well as beside
    # each call: counted over the functions the final text still defines.
    let left = sort!(unique(String[n for n in unheld_returns if occursin("\nfunction $(n)(", _funcs)]))
        isempty(left) || println("  wrap: $(length(left)) function(s) return a C++ object as a copy of its bytes that nothing ",
                                 "ends, because the build could not describe its type (the reason is beside each call): ",
                                 join(first(left, 8), ", "), length(left) > 8 ? ", …" : "")
    end

    # The manifest is written on every wrap, JIT mode included: JITManager
    # compiles only the thunks it lists, and without one it compiles a thunk for
    # every function in metadata (`test_thunk_manifest.jl`). It lands before the
    # AOT stage, so a refused wrap still records the set it derived.
    _write_thunk_manifest(get_output_path(config), needed_function_thunks)

    # AOT: wrap's last stage compiles exactly the thunks this text binds, then
    # the library is asked what it defines before call sites that assume it ship
    # — a slot resolving to C_NULL is a hard error on first call, found by a
    # user rather than by the wrap. When the stage writes no library,
    # `wrap_library` generates the wrapper again with JIT dispatch.
    #
    # The set comes from here and nowhere else. AOT used to run at build, before
    # this generator had decided it, and read the manifest an earlier wrap left:
    # a new package had none, its first wrap refused or fell back to JIT, and only
    # a second build and wrap converged. Without a stage (a direct call), the
    # caller supplies `thunks_lib_path` already built.
    if config.compile.aot_thunks
        if aot_stage !== nothing
            aot_stage(needed_function_thunks) || throw(AOTStageFailed(thunks_lib_path))
        end
        _assert_aot_thunks_present(_funcs, aot_fptr_taken, thunks_lib_path)
    end

    # The enum section last, against every other top-level name the module
    # binds, read off the text it will be written with (minus the enums and
    # the export line). An enumerator that would rebind one of them is
    # prefixed with its enum's name (`_render_enum_chunks`).
    # Imported types and their enumerators first, against the names the rest
    # of the module binds; then the own enums against everything, imports included.
    own_text = header * thunk_slots * init_block * metadata_section *
               _structs * union_accessor_defs * introspection * function_section * _funcs * footer
    # An enum emitted, or imported, only because a bare name was split by scope
    # takes no bare enumerator name from one that had it (`_split_new_enum_names`;
    # an import of that kind gives way to this library's other enums, `reserved`).
    fresh_enums = _split_new_enum_names(dwarf_structs, _sanitize_cpp_type_name)
    reserved = Set{String}(first(m) for c in enum_chunks if c isa _PendingEnum && !(c.name in fresh_enums)
                           for m in c.members)
    pending_names = union(_pending_enum_type_names(enum_chunks),
                          (String(first(m)) for c in enum_chunks if c isa _PendingEnum for m in c.members))
    (imports_section, imported_enum_names, managed_aliases) =
        _type_imports_chunk(dwarf_structs, _sanitize_cpp_type_name, metadata, get_output_path(config),
                            _toplevel_names(own_text); reserved = reserved, pending = pending_names)
    taken = _toplevel_names(own_text * imports_section)
    (rendered_enums, enum_member_names) = _render_enum_chunks(enum_chunks, taken; fresh = fresh_enums)
    # A member of an enum the old rule kept, which the collision rule prefixes,
    # also answers to the old prefix (`_legacy_enumerator_aliases`).
    legacy_enumerator_aliases = let enums = Tuple{String,String,Vector{String},Vector{String}}[]
        key_of = Dict(_sanitize_cpp_type_name(replace(String(k), r"^__enum__" => "")) => String(k)
                      for k in keys(dwarf_structs) if startswith(String(k), "__enum__"))
        for c in enum_chunks
            c isa _PendingEnum || continue
            l = _legacy_name_here(get(dwarf_structs, get(key_of, c.name, ""), nothing))
            l isa AbstractString || continue
            push!(enums, (c.name, _sanitize_cpp_type_name(l), String[first(m) for m in c.members],
                          get(enum_member_names, c.name, String[])))
        end
        for k in sort!(collect(String, keys(dwarf_structs)))
            imp = _import_of(dwarf_structs[k])
            imp === nothing && continue
            l = _legacy_name_here(dwarf_structs[k])
            en = get(imp, "enumerators", nothing)
            (l isa AbstractString && en isa AbstractVector) || continue
            name = _type_julia_spelling(k, _sanitize_cpp_type_name)
            push!(enums, (name, _sanitize_cpp_type_name(l),
                          String[String(e[1]) for e in en if e isa AbstractVector && length(e) >= 2],
                          get(imported_enum_names, name, String[])))
        end
        _legacy_enumerator_aliases(enums, union(Set{String}(keys(taken)), _pending_enum_type_names(enum_chunks),
                                                Set{String}(Iterators.flatten(values(enum_member_names)))))
    end
    # An enumerator that was prefixed only because dropped underscores made it
    # collide also answers to that name (`_underscore_enumerator_aliases`).
    underscore_aliases = _underscore_enumerator_aliases(
        enum_chunks, enum_member_names, union(keys(taken), first.(legacy_enumerator_aliases)), :cpp)
    _report_type_names()
    # The constants of anonymous enums, against everything bound by now
    # (`_anon_enum_constants_chunk`).
    _enums = join(rendered_enums) * _shared_name_alias_chunk(legacy_enumerator_aliases) *
             _underscore_enumerator_alias_chunk(underscore_aliases) *
             _anon_enum_constants_chunk(vcat(collect(Any, get(metadata, "header_anon_enum_constants", ())),
                                             _class_anon_enum_constants(dwarf_structs)),
                                        taken, enum_chunks, enum_member_names, _sanitize_cpp_type_name;
                                        also = vcat(first.(legacy_enumerator_aliases), first.(underscore_aliases)),
                                        enumerator = n -> _sanitize_enumerator(:cpp, n))

    # The library's typedef names of the types, which give way to every name
    # bound by now (`_typedef_aliases`).
    (_typedef_names, _typedefs_refused) = _typedef_aliases(
        metadata, union(_layout_names, imported_jl_names), union(keys(taken), keys(_toplevel_names(_enums))),
        vcat(_nested_aliases, _shared_aliases, _derived_aliases, _moved_aliases), _sanitize_cpp_type_name,
        _ccall_param_type)
    _report_typedef_aliases(_typedefs_refused)
    introspection *= _typedef_alias_chunk(_typedef_names, introspection)

    # The enum segment of the export list, at the position recorded above, in
    # the names the `@enum`s bind. An alias carries its canonical's members; an
    # imported enum's are the aliases the import section bound.
    enum_exports = String[]
    for enum_key in sort!(collect(enum_types))
        enum_name = _sanitize_cpp_type_name(replace(enum_key, "__enum__" => ""))
        push!(enum_exports, enum_name)
        append!(enum_exports, get(enum_member_names, enum_name, get(imported_enum_names, enum_name, String[])))
    end
    # ...and the names that types and their values had before a split by scope.
    append!(enum_exports, first.(_shared_aliases), first.(_derived_aliases), first.(legacy_enumerator_aliases),
            first.(_moved_aliases), first.(underscore_aliases), first.(_typedef_names))
    splice!(all_exports, enum_exports_at:enum_exports_at-1, enum_exports)

    export_statement = _export_statement(all_exports,
                                         imports_section * _enums * _structs * union_accessor_defs *
                                         introspection * _funcs)

    wrapper_content = join([header, thunk_slots, init_block, metadata_section, imports_section,
                            _enums, _structs,
                            union_accessor_defs, introspection, export_statement,
                            function_section, _funcs, footer])
    # The owning types of other libraries' classes, under the names just bound.
    wrapper_content = _name_imported_owners(wrapper_content, imported_owners, managed_aliases)
    if emitted_facts !== nothing
        # What a wrap leaves for the libraries after it (`_type_manifest`).
        emitted_facts["layouts"] = @isdefined(jl_layouts) ?
            Dict{String,Any}(k => Any[v[1], v[2]] for (k, v) in jl_layouts) : Dict{String,Any}()
        emitted_facts["class_risk"] = _blob_names
        # What ends an object of each class (`_blocking_enders!`).
        emitted_facts["deleters"] = vcat(sort!(collect(deleters_mangled)),
            sort!(Pair{String,String}[String(c) => String(i["deleter"]) for (c, i) in idiomatic_classes]))
        emitted_facts["enumerators"] = _enumerator_facts(enum_chunks, enum_member_names)
    end
    return (wrapper_content, needed_function_thunks)
end

