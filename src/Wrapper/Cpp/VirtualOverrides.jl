# VirtualOverrides.jl — what a C++ wrapper defines for a class whose virtual
# functions Julia can implement (docs/updates/JULIA_VIRTUAL_OVERRIDES.md):
# the owning type that makes such an object (`Managed<X>(args...; name = f)`),
# the C function per signature its slots hold, and the class's description.
# The build's half is `Builder/OverrideUnit.jl`, the run-time half
# `Runtime/CxxOverrides.jl`. GeneratorCpp calls these and decides nothing here
# itself. Part of `module Wrapper`.

"""
    _override_classes(metadata, struct_types, imported) -> (classes, skipped)

The classes of this module the build compiled a subclass for (its
`overrides`), by struct key, each with the wrapper's function that makes one
(`maker`), and the refused ones with their reasons. Metadata without the key
gives neither, and the wrapper is what it was. A library built under another
convention has every class refused by name, with what to do.
"""
function _override_classes(metadata::AbstractDict, struct_types, imported)
    classes = Dict{String,Any}()
    skipped = Pair{String,String}[]
    o = get(metadata, "overrides", nothing)
    o isa AbstractDict || return (classes, skipped)
    for s in get(o, "skipped", Any[])
        push!(skipped, String(s["class"]) => String(s["reason"]))
    end
    version = Int(get(o, "version", 0))
    makers = Dict{String,String}()
    based = Dict{Tuple{String,String},String}()       # (class, virtual function) => the function running the class's own version
    for f in get(metadata, "functions", Any[])
        b = get(f, "virtual_base", nothing)
        b isa AbstractDict && (based[(String(b["class"]), String(b["of"]))] =
            _julia_function_name("$(f["class"])_$(f["name"])", String(f["mangled"])))
        v = get(f, "virtual_override", nothing)
        v isa AbstractDict || continue
        makers[String(v["class"])] = _julia_function_name(String(f["name"]), String(f["mangled"]))
    end
    for c in get(o, "classes", Any[])
        key = String(c["class"])
        (key in struct_types && !imported(key)) || continue
        if version != CxxOverrides.CONVENTION
            push!(skipped, key => "the library was built by a RepliBuild whose subclass for it follows convention $version, " *
                                  "and this one serves $(CxxOverrides.CONVENTION). Run RepliBuild.build again")
        elseif !haskey(makers, key)
            push!(skipped, key => "the debug information does not describe the function that makes one")
        else
            classes[key] = merge(Dict{String,Any}(c), Dict{String,Any}("maker" => makers[key],
                "based" => Dict{String,String}(sym => n for ((k, sym), n) in based if k == key)))
        end
    end
    return (classes, skipped)
end

"The keyword a virtual function is given by: its C++ name, an operator's as its functions are named, a word Julia keeps with a `_`."
function _override_keyword(name::AbstractString, mangled::AbstractString)::String
    n = String(name)
    if startswith(n, "operator") && !Base.isidentifier(n)
        token = String(strip(n[9:end]))
        n = haskey(_OPERATOR_WORDS, token) ? "operator" * _OPERATOR_WORDS[token] : _curated_function_name(n, mangled)
    end
    return n in _JULIA_RESERVED_WORDS ? n * "_" : n
end

"""
    _override_base_names(classes) -> Set{String}

The functions that run a class's own version of a virtual function, which the
module does not export.
"""
_override_base_names(classes::AbstractDict) = Set{String}(n for c in values(classes) for n in values(c["based"]))

"""
    _override_smart_section(classes, own_types, kinds) -> String

One line per smart pointer type an object of a class can be given to, where the
build described that type (`own_types`); its kind joins `kinds`, the ones the
wrapper defines.
"""
function _override_smart_section(classes::AbstractDict, own_types, kinds::AbstractDict)::String
    io = IOBuffer()
    for key in sort!(collect(keys(classes))), s in get(classes[key], "smart", ())
        facts = get(own_types, String(s["key"]), nothing)
        kind = facts isa AbstractDict ? _kind_from_facts(String(s["key"]), facts) : nothing
        (kind === nothing || kind.pointee === nothing || kind.align > 16 || kind.size <= 0) && continue
        kinds[kind.id] = kind
        println(io, "RepliBuild.CxxOverrides.held_by!($(_override_const(classes[key])), $(_ownership_const(kind)), ",
                "$(repr(String(s["symbol"]))), $(startswith(String(s["key"]), "shared_ptr<")))")
    end
    lines = String(take!(io))
    return isempty(lines) ? "" : "# The smart pointers such an object can be given to\n" * lines * "\n"
end

# The class one pointer or reference in a C++ spelling leads to (`ns::Data
# const&` is `ns::Data`), or `nothing`: a pointer to a pointer, a function.
function _override_pointee(spelling::AbstractString)
    t = strip(String(spelling))
    occursin('(', _outside_template_args(t)) && return nothing
    t = strip(replace(t, r"\s*\bconst$" => ""))
    cut = endswith(t, "&&") ? 2 : (endswith(t, "&") || endswith(t, "*")) ? 1 : 0
    cut == 0 && return nothing
    t = strip(replace(strip(chop(t; tail = cut)), r"^(?:(?:const|volatile)\s+)+|(?:\s+(?:const|volatile))+$" => ""))
    return (isempty(t) || endswith(t, "*") || endswith(t, "&")) ? nothing : String(t)
end

_override_const(c) = "_RB_OVER_$(Int(c["id"]))"
_in_doc(s) = replace(String(s), "\\" => "\\\\", "\"" => "\\\"", "\$" => "\\\$", r"[\r\n]+" => " ")

"""
    _override_managed_chunk(c, name, deleter, adopts, plain, conversions) -> String

The owning type of a class Julia can implement: `Managed<name>` with one field
more than any other (`made`: the Julia side of an object made here, `nothing`
for an object the library made). `deleter` ends the latter as it does for any
class, `plain` is the wrapper's function making an ordinary object with `new`
(or `nothing`), and `conversions` the bases it passes for by address.
`adopts` is false where C++ could not delete an object of the class through
its pointer: only one made here is then taken.
"""
function _override_managed_chunk(c::AbstractDict, name::AbstractString, deleter::AbstractString, adopts::Bool,
                                 plain::Union{Nothing,AbstractString}, conversions)::String
    M = "Managed$name"
    type = _in_doc(c["type"])
    lines = String[]
    for m in c["methods"]
        push!(lines, "  * `$(_override_keyword(m["name"], m["symbol"]))`: `$(_in_doc(m["demangled"]))`" *
                     (m["pure"] ? ", pure virtual" : "") *
                     (haskey(c["based"], m["symbol"]) ? "; the class's own version is `$(c["based"][m["symbol"]])(x, ...)`" : ""))
    end
    left = isempty(c["left"]) ? "" : "\nNot from Julia (the class's own version runs):\n" *
        join(("  * `$(_in_doc(l["function"]))`: $(_in_doc(l["reason"]))" for l in c["left"]), "\n") * "\n"
    pure = unique(_override_keyword(m["name"], m["symbol"]) for m in c["methods"] if m["pure"])
    solo = length(pure) == 1 ? "\n    $M(f, args...; functions...)      # f is `$(pure[1])`; also with `do`" : ""
    smart = isempty(get(c, "smart", ())) ? "" : "\nWhere the library takes a smart pointer by value (" *
        join(("`$(_in_doc(s["type"]))`" for s in c["smart"]), ", ") * "), pass this object: the\nlibrary then owns it. " *
        "`RepliBuild.shared(x)` makes a `std::shared_ptr` to keep and pass more than once.\n"
    without = plain === nothing ? "" : "    isempty(functions) && return $M($plain(args...))\n"
    refuse = adopts ? "" : """
            made === nothing && Base.error("C++ cannot delete a `$type` through a pointer to it, so $M owns only the objects it makes")
    """
    return """
    mutable struct $M
        handle::Ptr{$name}
        made::Union{Nothing,RepliBuild.CxxOverrides.Object}

        function $M(ptr::Ptr{$name}, made::Union{Nothing,RepliBuild.CxxOverrides.Object} = nothing)
            if ptr == C_NULL
                Base.error("Cannot wrap NULL pointer in $M")
            end
    $(refuse)        obj = new(ptr, made)
            finalizer(_rb_end_$M, obj)
            return obj
        end
    end

    # One Julia implements is deleted through its own class, unless the library
    # has deleted it already; any other as every $name is
    function _rb_end_$M(x::$M)
        h = x.handle
        h == C_NULL && return nothing
        x.handle = Ptr{$name}(C_NULL)
        if x.made === nothing
            ccall((:$deleter, LIBRARY_PATH), Cvoid, (Ptr{$name},), h)
        else
            RepliBuild.CxxOverrides.finish!(x.made, h)
        end
        return nothing
    end
    RepliBuild.release!(x::$M) = _rb_end_$M(x)
    RepliBuild.isalive(x::$M) = x.handle != C_NULL && !RepliBuild.CxxOverrides.gone(x.made)

    unsafe_convert(::Type{Ptr{$name}}, obj::$M) = RepliBuild.CxxOverrides.handle(obj)
    unsafe_convert(::Type{Ptr{Cvoid}}, obj::$M) = Ptr{Cvoid}(RepliBuild.CxxOverrides.handle(obj))
    Base.cconvert(::Type{Ref{$name}}, obj::$M) = obj
    unsafe_convert(::Type{Ref{$name}}, obj::$M) = RepliBuild.CxxOverrides.handle(obj)
    $(join(("unsafe_convert(::Type{Ptr{$b}}, obj::$M) = Ptr{$b}(RepliBuild.CxxOverrides.handle(obj))\n" for b in conversions)))
    \"\"\"
        $M(args...; functions...) -> $M$solo

    Make a C++ `$type` whose virtual functions are Julia functions, each given by
    its C++ name; `args` go to the C++ constructor. It passes wherever C++ takes a
    `$type*` or a `$type&`, and C++ calls the Julia functions, from any thread and for
    as long as it has the object. A function not given keeps the class's own version.

    $(join(lines, "\n"))
    $left
    Keep this object for as long as the library may use it: it is deleted when
    Julia collects it, or at `RepliBuild.release!(x)`. `RepliBuild.disown!(x)`
    hands it to a library that deletes it itself.
    $smart\"\"\"
    function $M(args...; functions...)
    $(without)    return RepliBuild.CxxOverrides.make($M, $(_override_const(c)), $(c["maker"]), args, functions)
    end

    export $M

    """
end

"""
    _override_section(classes, struct_of) -> String

One plain C function per signature the classes' virtual functions have (never a
closure made a C function: it is given the slot, which holds the Julia
function), the function answering its address at run time, and one description
per class. A pointer or reference to a class this module has a struct for
(`struct_of`, from its C++ name) is typed; any other is `Ptr{Cvoid}`.
"""
function _override_section(classes::AbstractDict, struct_of)::String
    isempty(classes) && return ""
    io = IOBuffer()
    println(io, "# =============================================================================")
    println(io, "# Virtual functions implemented in Julia")
    println(io, "# =============================================================================")
    println(io, "# Per signature the C function C++ calls (it takes what holds the Julia function")
    println(io, "# first), and per class what the build's compiler said of its virtual functions.")
    println(io)
    entries = Dict{Tuple{String,Vector{String}},Int}()
    described = IOBuffer()
    for key in sort!(collect(keys(classes)))
        c = classes[key]
        println(described, "const $(_override_const(c)) = RepliBuild.CxxOverrides.Class($(repr(String(c["type"]))), $(CxxOverrides.CONVENTION), ",
                "$(repr(String(c["end_symbol"]))), LIBRARY_PATH, [")
        for m in c["methods"]
            ret = CxxFunctions.c_type(m["ret"]...)
            args = String[]
            for (a, spelled) in zip(m["args"], m["parameters"])
                t = CxxFunctions.c_type(a...)
                if t == "Ptr{Cvoid}"
                    to = _override_pointee(String(spelled))
                    jn = to === nothing ? nothing : struct_of(to)
                    jn === nothing || (t = "Ptr{$jn}")
                end
                push!(args, t)
            end
            id = get!(entries, (ret, args)) do
                n = length(entries)
                _override_entry(io, n, ret, args)
                n
            end
            println(described, "    RepliBuild.CxxOverrides.Member(:$(_override_keyword(m["name"], m["symbol"])), ",
                    "$(repr(String(m["demangled"]))), $(m["pure"]), $(m["throws"]), $ret, ",
                    "($(join(args, ", "))$(length(args) == 1 ? "," : "")), _rb_over_pointer_$id),")
        end
        println(described, "])")
        println(described)
    end
    return String(take!(io)) * String(take!(described))
end

function _override_entry(io, id, ret, args)
    text = ret == CxxFunctions.TEXT
    c_ret = text ? "Cvoid" : ret
    lead = vcat(["slot" => "Ptr{Cvoid}", "thrown" => "Ptr{Culonglong}"],
                text ? ["sink" => "Ptr{RepliBuild.CxxFunctions.TextSink}"] : Pair{String,String}[])
    all = vcat(lead, ["a$i" => CxxFunctions.entry_type(t) for (i, t) in enumerate(args)])
    println(io, "_rb_over_entry_$id($(join(("$n::$t" for (n, t) in all), ", ")))::$c_ret =")
    println(io, "    RepliBuild.CxxOverrides.callback($(join(vcat([ret], first.(all)), ", ")))")
    println(io, "_rb_over_pointer_$id() = @cfunction(_rb_over_entry_$id, $c_ret, ($(join(last.(all), ", ")),))")
    println(io)
end

"The wrap's lines on the classes Julia can implement, the functions of them it cannot, and the refused classes."
function _report_overrides(classes::AbstractDict, skipped, sanitize)
    short(xs, n = 8) = join(first(xs, n), ", ") * (length(xs) > n ? ", …" : "")
    if !isempty(classes)
        names = sort!(["Managed" * sanitize(k) for k in keys(classes)])
        println("  wrap: $(length(names)) class(es) have virtual functions Julia can implement ",
                "(`Managed<X>(args...; name = f)`): ", short(names))
        left = [String(l["function"]) => String(l["reason"]) for k in sort!(collect(keys(classes))) for l in classes[k]["left"]]
        isempty(left) || println("  wrap: $(length(left)) virtual function(s) of them cannot be a Julia function and keep the ",
                                 "class's own version: ", short(["$f ($w)" for (f, w) in left], 6))
    end
    isempty(skipped) && return nothing
    why = Dict{String,Vector{String}}()
    foreach(((k, w),) -> push!(get!(() -> String[], why, w), k), skipped)
    println("  wrap: $(length(skipped)) class(es) with virtual functions cannot be implemented in Julia: ",
            short(["$(short(why[w], 4)) ($w)" for w in sort!(collect(keys(why)))], 6))
    return nothing
end
