# StreamsCpp.jl — a Julia `IO` where a C++ function takes a standard stream
#
# What the C++ generator decides and writes for a `std::ostream&` or
# `std::istream&` parameter: which positions take a Julia `IO`, how they are
# spelled in a signature, the lines a body runs before the call, and the
# module's makers of a stream that lasts. The build's compiler said which types
# are the standard streams (the metadata's `ownership`, `streams`:
# `OwnershipUnit.STREAM_PREAMBLE`), and `CxxStreams` is what the text calls.

const _STREAMS = "RepliBuild.CxxStreams"

"""
    _stream_plan(name, entry) -> NamedTuple | String

What a wrapper does with the standard stream `name` the metadata describes:
its row's `id`, whether it is `input`, its functions' names, and `lasting`, `false` here: whether
a position takes only a stream that lasts (`_string_stream_positions`). A `String` is
why it takes no Julia `IO`: a library built with a convention this runtime
does not serve (`CxxStreams.SERVED`). The position then stays what it was.
"""
function _stream_plan(name::AbstractString, entry)
    version = Int(get(entry, "version", 0))
    version in CxxStreams.SERVED ||
        return "C++ `$name` takes no Julia IO: the library was built by a RepliBuild whose functions for it follow " *
               "convention $version, and this one serves $(first(CxxStreams.SERVED)) to $(last(CxxStreams.SERVED)). " *
               "Run RepliBuild.build again"
    return (id = Int(entry["id"]), name = String(name), input = get(entry, "input", false) == true, version = version,
            symbols = String[String(entry[k]) for k in ("new_symbol", "base_symbol", "data_symbol", "clear_symbol",
                                                        "end_symbol")], lasting = false)
end

"""
    _stream_plans(ownership) -> (plans, refusals)

Every standard stream the metadata's `ownership` describes, by name
(`_stream_plan`): the ones this runtime serves, and why any other is not taken.
Both empty for metadata from before the build asked.
"""
function _stream_plans(ownership)
    plans = Dict{String,Any}()
    refusals = Dict{String,String}()
    streams = ownership isa AbstractDict ? get(ownership, "streams", nothing) : nothing
    streams isa AbstractDict || return (plans, refusals)
    for name in sort!(collect(String, keys(streams)))
        p = _stream_plan(name, streams[name])
        p isa String ? (refusals[name] = p) : (plans[name] = p)
    end
    return (plans, refusals)
end

"""
    _stream_positions(functions, plans, structs, record_abi) -> Dict{Tuple{String,Int},NamedTuple}

The parameters that take a Julia `IO`, by the function's symbol and the
parameter's place in its metadata: the ones `OwnershipUnit.stream_keys` names
whose type has a plan. The routing, the overload prediction and the function
loop read this one table. The string streams' own classes are not in it until
the overloads beside them are known (`_string_stream_positions`).
"""
function _stream_positions(functions, plans::AbstractDict, structs, record_abi)
    out = Dict{Tuple{String,Int},NamedTuple}()
    isempty(plans) && return out
    for f in functions
        for (i, name, _) in OwnershipUnit.stream_keys(f, structs, record_abi)
            name in OwnershipUnit.STRING_STREAMS && continue
            p = get(plans, name, nothing)
            p === nothing || (out[(String(get(f, "mangled", "")), i)] = p)
        end
    end
    return out
end

"""
    _string_stream_positions(functions, plans, structs, record_abi, spellings) -> Dict{Tuple{String,Int},NamedTuple}

The parameters that refer to a string stream's own class (`std::ostringstream&`,
`std::istringstream&`, `const` or not) and take what a stream position takes: a
stream that lasts, and a Julia `IO`, as `_stream_positions` answers. Asked of
the overloads beside each (`_positions_taking_more`, with `spellings`), since
such a position was a plain reference: where an `IO` would be ambiguous it takes
only the stream that lasts, and where that would move a call it stays what it
was. A `const std::ostringstream&` takes only one that lasts, too: the function
reads what was written, and one made for an `IO` is empty.
"""
function _string_stream_positions(functions, plans::AbstractDict, structs, record_abi, spellings)
    out = Dict{Tuple{String,Int},NamedTuple}()
    any(in(OwnershipUnit.STRING_STREAMS), keys(plans)) || return out
    found = Dict{Tuple{String,Int},Tuple{String,Any,Bool}}()        # position => (type, plan, only one that lasts)
    for f in functions
        m = String(get(f, "mangled", ""))
        haskey(spellings, m) || continue
        for (i, name, _) in OwnershipUnit.stream_keys(f, structs, record_abi)
            (name in OwnershipUnit.STRING_STREAMS && haskey(plans, name)) || continue
            c = JLCSIRGenerator.FunctionGen._outside_template_args(String(get(f["parameters"][i], "c_type", "")))
            found[(m, i)] = (name, plans[name], !plans[name].input && occursin(r"\bconst\b", c))
        end
    end
    lasts(plan) = "$(_STREAMS).$(plan.input ? "InStream" : "OutStream")"
    ask(positions, forms) = _positions_taking_more(spellings, Dict{Tuple{String,Int},_Wanted}(
        k => (id = found[k][1], forms = forms(found[k])) for k in positions))
    any_io = ask(keys(found), ((_, plan, only),) -> only ? [lasts(plan)] : [lasts(plan), "Base.IO"])
    foreach(k -> out[k] = merge(found[k][2], (lasting = found[k][3],)), any_io)
    left = setdiff(keys(found), any_io)
    foreach(k -> out[k] = merge(found[k][2], (lasting = true,)), ask(left, ((_, plan, _),) -> [lasts(plan)]))
    return out
end

# Whether a sibling's parameter takes a Julia string or a byte vector, or may:
# characters, bytes and untyped memory behind a pointer, any `std::string`, a
# view of characters, an array or a list of initial values of anything (a byte
# vector is converted there).
function _takes_text_or_bytes(c_type::AbstractString, ctype::AbstractString, structs, record_abi)::Bool
    FG = JLCSIRGenerator.FunctionGen
    c = String(c_type)
    occursin(r"^(?:Any|Cstring|(?:Ptr|Ref)\{(?:Cvoid|UInt8|Int8|Cchar|Cuchar)\})$", ctype) && return true
    occursin("basic_string", FG._outside_template_args(c)) && return true
    occursin(r"\bstd::(?:__\w+::)?string\b", c) && return true
    return FG.text_view_key(c, structs, record_abi) !== nothing || FG.array_key(c) !== nothing ||
           FG.list_key(c) !== nothing || FG.element_view_key(c, structs, record_abi) !== nothing
end

"""
    _stream_text_positions(functions, positions, struct_types, takes) -> Set{Tuple{String,Int}}

The input-stream parameters (`positions`, `_stream_positions`) that also take a
Julia string and a byte vector: those where no other function of the same Julia
name and as many arguments (a receiver counted) takes text or bytes at that
argument (`takes(func, i)`), or has its receiver there. Where one does
(`parse(std::string_view)` beside `parse(std::istream&)`), a string goes where
it went before there were streams, and the stream takes an `IO`.
"""
function _stream_text_positions(functions, positions::AbstractDict, struct_types, takes)
    out = Set{Tuple{String,Int}}()
    any(p -> p.input, values(positions)) || return out
    # (name, number of arguments) => (function, what its argument numbers are ahead of its parameters')
    groups = Dict{Tuple{String,Int},Vector{Tuple{Any,Int}}}()
    for f in functions
        get(f, "is_vararg", false) == true && continue
        (name, _, injected) = _overload_receiver(f, struct_types)
        n = length(get(f, "parameters", Any[])) + (injected ? 1 : 0)
        push!(get!(() -> Tuple{Any,Int}[], groups, (name, n)), (f, injected ? 1 : 0))
    end
    for members in values(groups), (f, shift) in members
        m = String(get(f, "mangled", ""))
        for i in eachindex(get(f, "parameters", Any[]))
            p = get(positions, (m, i), nothing)
            (p === nothing || !p.input || p.lasting) && continue
            beside = any(members) do (g, gshift)
                String(get(g, "mangled", "")) == m && return false
                j = i + shift - gshift
                j < 1 && return true                               # its injected receiver
                String(get(g["parameters"][j], "name", "")) == "this" || takes(g, j)
            end
            beside || push!(out, (m, i))
        end
    end
    return out
end

"""
The Julia type a position takes once it also takes a Julia `IO` for a standard
stream: what it took, an `IO`, and a stream that lasts (`CxxStreams.OutStream`,
`InStream`); with `text`, a string and a byte vector too
(`_stream_text_positions`), and with `plan.lasting` neither the `IO` nor those.
`Any` stays `Any`. The function loop and the
overload prediction both spell it through this.

It is a `Union` and not `::Any` because the position never was: a reference to
a stream took a typed `Ref` or `Ptr` alone, so it was a method of its own
beside an overload whose parameter is `::Any` (a `const char*`), and it still
is; as `::Any` the two would be one signature, and the other overload would be
spelled strictly and lose arguments it took.
"""
_stream_param_spelling(spelled::AbstractString, plan, text::Bool) =
    spelled == "Any" ? "Any" :
    "Union{" * (plan.lasting ? "" : "Base.IO, ") * "$(_STREAMS).$(plan.input ? "InStream" : "OutStream"), " *
    (plan.input && text ? "AbstractString, AbstractVector{UInt8}, " : "") * "$(spelled)}"

"The wrapper's constant for a standard stream (`_stream_kind_chunk` defines the ones its text names)."
_stream_const(plan) = "_RB_STREAM_$(plan.id)"

"""
    _stream_setup_text(stream_params, param_names, pointer_types) -> (setup, syms, addresses)

The lines a body runs before the call for its stream parameters
(`stream_params`, one entry per parameter: `nothing` or a plan):
`_rb_iN = CxxStreams.stream_arg(…)`, whose address (`addresses[N]`) the call is
given. What was made is written back after the call (`written!`) and ended
(`settle!`). `pointer_types` is what `pointer_arg` was told of each position,
which is how an argument that is no `IO` passes as it did.
"""
function _stream_setup_text(stream_params, param_names, pointer_types)
    setup = ""
    syms = String[]
    addresses = Pair{Int,String}[]
    for (i, plan) in enumerate(stream_params)
        plan === nothing && continue
        sym = "_rb_i$(i)"
        push!(syms, sym)
        was = something(pointer_types[i], "Ptr{RepliBuild.JITManager.Opaque}")
        setup *= "$sym = $(_STREAMS).$(plan.lasting ? "lasting_arg" : "stream_arg")($(_stream_const(plan)), $was, $(param_names[i]))\n    "
        push!(addresses, i => "$sym.ptr")
    end
    return (setup, syms, addresses)
end

"""
    _is_stream_keeping_constructor(func) -> Bool

Whether `func` (a row of the metadata's functions) makes an object: a
constructor under its own name, whichever symbol stands behind it (a call with
default arguments left out has the member's name), one inherited from a base
(`CI1`, `CI2`, which the demangler names after the base), or a function the
build compiled that runs `new` (`heap_constructor`). A stream parameter of one
takes no temporary (`CxxStreams.kept_output`).
"""
function _is_stream_keeping_constructor(func)::Bool
    haskey(func, "heap_constructor") && return true
    class = String(get(func, "class", ""))
    isempty(class) && return false
    name = String(first(split(String(get(func, "name", "")), '<'; limit = 2)))
    bare = _bare_type_name_cpp(class)
    (isempty(name) || isempty(bare) || startswith(name, "~")) && return false
    return name == bare || occursin(Regex("\\d\\Q$bare\\E(?:I.*?E)?CI[12]"), String(get(func, "mangled", "")))
end

"""
    _stream_kept_text(stream_params, param_names, makers, module_name, julia_name) -> String

The first lines of a constructor's body: one check per stream parameter, before
anything is made or read (`CxxStreams.kept_output`, `kept_input`), naming the
module's maker (`_stream_maker_names`).
"""
function _stream_kept_text(stream_params, param_names, makers, module_name, julia_name)::String
    out = ""
    for (i, plan) in enumerate(stream_params)
        plan === nothing && continue
        call = "$(module_name).$(plan.input ? makers.input * "(…)" : makers.output * "()")"
        out *= "$(_STREAMS).$(plan.input ? "kept_input" : "kept_output")($(param_names[i]), $(repr(julia_name)), $(repr(call)))\n    "
    end
    return out
end

"Whether a function's return, of C type `c_type`, is the address of a standard stream (`CxxStreams.returned`)."
function _returns_stream(c_type::AbstractString)::Bool
    t = JLCSIRGenerator.FunctionGen._strip_top_cv(String(strip(c_type)))
    (endswith(t, "&") || endswith(t, "*")) || return false
    return occursin(r"\bbasic_\w*stream\b", JLCSIRGenerator.FunctionGen._outside_template_args(t)) ||
           occursin(r"\bstd::[io]stream\b", t)
end

"""
    _stream_kind_chunk(text, plans) -> String

One `const _RB_STREAM_<id> = RepliBuild.CxxStreams.Kind(…)` per standard stream
the FINAL text names, in id order.
"""
function _stream_kind_chunk(text::AbstractString, plans::AbstractDict)
    ids = Set{Int}(parse(Int, m.captures[1]) for m in eachmatch(r"\b_RB_STREAM_(\d+)\b", text))
    isempty(ids) && return ""
    io = IOBuffer()
    println(io, "# The standard streams this wrapper takes a Julia IO for: the functions the build compiled that")
    println(io, "# make a string stream, read what was written to it and end it (found in the library at first use).")
    for p in sort!(collect(values(plans)); by = p -> p.id)
        p.id in ids || continue
        println(io, "const $(_stream_const(p)) = $(_STREAMS).Kind($(repr(p.name)), $(p.input), $(p.version), ",
                join(repr.(p.symbols), ", "), ", LIBRARY_PATH)")
    end
    println(io)
    return String(take!(io))
end

"The names of a module's two stream makers: a name in `taken` (a function or type of the library) is passed over for `make_<name>`."
function _stream_maker_names(taken)
    unused(name) = (while name in taken; name = "make_" * name; end; name)
    return (output = unused("std_ostringstream"), input = unused("std_istringstream"))
end

"""
    _stream_maker_chunks(plans, positions, makers) -> Vector{String}

The functions a module makes a stream that lasts with, where some parameter
takes one: `std_ostringstream()` and `std_istringstream(input)`, under the names
of `makers` (`_stream_maker_names`).
"""
function _stream_maker_chunks(plans::AbstractDict, positions::AbstractDict, makers)
    isempty(positions) && return String[]
    out = String[]
    o = get(plans, "std::ostream", nothing)
    if o !== nothing
        name = makers.output
        push!(out, """
        \"\"\"
            $name() -> $(_STREAMS).OutStream

        A C++ `std::ostringstream` that lasts until Julia collects it or
        `RepliBuild.release!(s)` ends it. Pass it where a function keeps the
        `std::ostream` it is given. `take!(s)` gives the bytes written so far and
        empties it; `String(take!(s))` is their text.
        \"\"\"
        $name() = $(_STREAMS).output($(_stream_const(o)))

        """)
    end
    i = get(plans, "std::istream", nothing)
    if i !== nothing
        name = makers.input
        push!(out, """
        \"\"\"
            $name(input) -> $(_STREAMS).InStream

        A C++ `std::istringstream` holding a copy of `input` (a string or a byte
        vector), which lasts until Julia collects it or `RepliBuild.release!(s)` ends
        it. Pass it where a function keeps the `std::istream` it is given, or where
        several calls read on from where the last one stopped.
        \"\"\"
        $name(input::Base.Union{AbstractString, AbstractVector{UInt8}}) = $(_STREAMS).input($(_stream_const(i)), input)

        """)
    end
    return out
end

"A docstring's line on a parameter that takes a Julia `IO` (`_stream_positions`)."
_stream_param_doc(name::AbstractString, plan, text::Bool, constructor::Bool = false) = (plan.lasting && !constructor) ?
    "- `$name`: a stream from this module's `$(plan.input ? "std_istringstream" : "std_ostringstream")`" : constructor ?
    "- `$name`: a stream from this module's `$(plan.input ? "std_istringstream" : "std_ostringstream")`, kept for as long " *
    "as the object. A Julia `IO`$(plan.input ? ", a string or bytes are" : " is") refused: the object would keep a stream that " *
    "ends with this call" : plan.input ?
    "- `$name`: a Julia `IO` (read to its end before the call)$(text ? ", a string or a byte vector" : ""), or a stream " *
    "from this module's `std_istringstream`, which is what to pass if the function keeps it" :
    "- `$name`: a Julia `IO` (written to once the call has returned), or a stream from this module's " *
    "`std_ostringstream`, which is what to pass if the function keeps it"

"""
    _report_streams(positions, refusals, not_streams, constructors)

The wrap's lines for streams: how many functions take a Julia `IO`, how many of
the `constructors` (symbols) take only a stream that lasts, each
standard stream the build described that the wrapper does not carry, with why,
and the types named like one that take no `IO`. Silent for a library with none.
"""
function _report_streams(positions::AbstractDict, refusals::AbstractDict, not_streams, constructors)
    symbols = Set{String}(m for ((m, _), p) in positions if !p.lasting || m in constructors)
    kept = count(in(constructors), symbols)
    n = length(symbols) - kept
    n > 0 && println("  wrap: $n function(s) take a Julia IO where C++ takes a std::ostream& or a std::istream&")
    kept > 0 && println("  wrap: $kept constructor(s) take a std::ostream& or a std::istream&, which the object usually keeps: ",
                        "a Julia IO is refused there, and a stream from the module's std_ostringstream or std_istringstream passes")
    for name in sort!(collect(keys(refusals)))
        println("  wrap: ", refusals[name])
    end
    for s in not_streams
        s isa AbstractDict || continue
        println("  wrap: C++ `$(replace(String(get(s, "key", "")), r"[\r\n]" => " "))&` takes no Julia IO: ",
                replace(String(get(s, "reason", "")), r"[\r\n]" => " "))
    end
    return
end
