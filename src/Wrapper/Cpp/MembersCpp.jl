# MembersCpp.jl — how a wrapper reads and writes the members of a live C++ object:
# what the generator decides and the text it writes.
#
# The build asked its compiler what the members of the library's records are
# (`Builder/OwnershipMembers.jl`: the metadata's `ownership.members`), and marked the
# ones no one may write (`readonly`) or C++ does not copy as bytes (`nontrivial`).
# `RepliBuild.CxxMembers` has a form per kind of member; here each record gets one
# method naming its members' (`CxxObjects.members`), and each member type one constant.
# GeneratorCpp records what it emitted (`member_records`) and calls `_members_section`
# once the text of the structs is final.

const _MEM = "RepliBuild.CxxMembers"

"""
What GeneratorCpp says of the members of one type it emitted: `form`, how the type holds
them (`:fields`, a field each; `:blob`, a byte region; `:bits`, a record with bitfields;
`:factory`, a class whose name is bound to its owning handle), and `(name, field type or
nothing, the metadata's member)` per member, in layout order.
"""
_member_record(form::Symbol, members) = (form = form, members = collect(Any, members))
_member_record(form::Symbol, members, names) =
    _member_record(form, [(n, nothing, m) for (n, m) in zip(names, members) if n !== nothing])

const _MEMBER_PLAIN = Set(["Cint", "Cuint", "Cchar", "Cuchar", "Cshort", "Cushort", "Clong", "Culong", "Clonglong", "Culonglong",
                           "Cfloat", "Cdouble", "Csize_t", "Cssize_t", "Cptrdiff_t", "Bool", "Int8", "UInt8", "Int16", "UInt16",
                           "Int32", "UInt32", "Int64", "UInt64", "Float32", "Float64", "Int128", "UInt128", "Cwchar_t"])

"""
    _member_plain_type(julia_type, resolve) -> Union{Nothing,String}

The type a member with no field of its own is read as, for the metadata's `julia_type`:
a number, a pointer (its target where the module has a type for it), an array of one,
or what `resolve(name)` gives for a record or an enum of the library. `nothing` where the
module can name none.
"""
function _member_plain_type(julia_type::AbstractString, resolve)
    t = String(strip(julia_type))
    t in _MEMBER_PLAIN && return t
    m = match(r"^NTuple\{(\d+),\s*(.+)\}$", t)
    if m !== nothing
        e = _member_plain_type(m.captures[2], resolve)
        return e === nothing ? nothing : "NTuple{$(m.captures[1]), $e}"
    end
    m = match(r"^Ptr\{(.+)\}$", t)
    if m !== nothing
        e = startswith(m.captures[1], "Ptr{") ? nothing : resolve(String(m.captures[1]))
        return e === nothing ? "Ptr{Cvoid}" : "Ptr{$e}"
    end
    return resolve(t)
end

# The records that hold, at any depth by value, a member C++ lets no one assign: such a
# record has no assignment, though its bytes copy. (None for metadata that marks no member.)
function _readonly_records(structs)
    held = Dict{String,Vector{String}}()     # a record => the ones it holds or derives from
    out = Set{String}()
    for (k, def) in structs
        def isa AbstractDict || continue
        any(m -> m isa AbstractDict && haskey(m, "readonly") && get(m, "offset", nothing) !== nothing, get(def, "members", Any[])) &&
            push!(out, String(k))
    end
    isempty(out) && return out
    for (k, def) in structs
        def isa AbstractDict || continue
        spelled = vcat(String[replace(String(get(m, "c_type", "")), r"(?:\[\d*\])+$" => "") for m in get(def, "members", Any[])
                              if m isa AbstractDict && get(m, "offset", nothing) !== nothing],
                       String[replace(String(get(b, "type", "")), r"^(?:class|struct)\s+" => "") for b in get(def, "base_classes", Any[])
                              if b isa AbstractDict])
        held[String(k)] = String[x for x in (_member_record_key(c, structs) for c in unique(spelled)) if x !== nothing]
    end
    grew = true
    while grew
        grew = false
        for (k, hs) in held
            (k in out || !any(in(out), hs)) && continue
            push!(out, k)
            grew = true
        end
    end
    return out
end
function _member_record_key(c_type::AbstractString, structs)
    FG = JLCSIRGenerator.FunctionGen
    t = FG._strip_top_cv(String(c_type))
    occursin(r"[*&(\[]", FG._outside_template_args(t)) && return nothing
    for c in FG._scope_suffixes(t)
        haskey(structs, c) && return String(c)
    end
    return nothing
end

const _WHY_CONST = "C++ declares it `const`"
const _WHY_REFERENCE = "it is a C++ reference, which refers to one object for as long as its record lives"
const _WHY_NO_ASSIGN = "C++ cannot assign it: it holds a `const` member or a reference"

"""
    _member_form(key, entry, ctx, record_abi; pointee_struct) -> (text, kinds, why)

The form (`RepliBuild.CxxMembers`) of a member whose type the build described: the text
of its constant's value and the ownership kinds that names; `text` is `nothing` where the
wrapper has no Julia value for it, with why.
"""
function _member_form(key::AbstractString, entry::AbstractDict, ctx::_ContainerContext, record_abi; pointee_struct)
    routine(k) = "$(_MEM).Routine($(repr(String(get(entry, k, "")))), LIBRARY_PATH)"
    writable(text, ok, why) = ok ? text : "$(_MEM).ReadOnly($text, $(repr(why)))"
    how = String(get(entry, "how", ""))
    if how == "text"
        r = _string_member_reader(key, Int(get(entry, "size", 0)), record_abi)
        r === nothing && return (nothing, Any[], "the build did not record how its characters are read")
        return ("$(_MEM).Text($(_reader_literal(r)), $(routine("set_symbol")))", Any[], "")
    elseif how == "view"
        v = Int(get(entry, "version", 0))
        (v in StdStrings.VIEW_SERVED && haskey(entry, "read_symbol")) ||
            return (nothing, Any[], "the library was built by a RepliBuild whose function for it follows convention $v. Run RepliBuild.build again")
        jn = String(_sanitize_cpp_type_name(String(key)))
        return ("$(_MEM).Characters{$(ctx.value_struct(jn) ? jn : "Cvoid")}($(repr(String(key))), $(routine("read_symbol")))", Any[], "")
    elseif how == "chars"
        tp = _text_type_plan(key, entry, ctx.structs, record_abi; value_struct = ctx.value_struct)
        tp isa NamedTuple || return (nothing, Any[], tp === nothing ? "the build did not describe it" : tp)
        text = "$(_MEM).Chars{$(tp.laid ? tp.T : "Cvoid")}($(_text_expr(tp)), $(routine("set_symbol")))"
        return (writable(text, tp.builds && !tp.view, tp.view ?
                         "it is a view of characters, which holds no text of its own: call a function of the library that sets it" :
                         "C++ gives no way to build one from its characters"), Any[tp.kind], "")
    elseif how == "array"
        ap = _array_plan_of(key, entry, ctx.structs; value_struct = ctx.value_struct, enum_name = ctx.enum_name)
        ap isa NamedTuple || return (nothing, Any[], ap === nothing ? "the build did not describe it" : ap)
        ctx.arrays[ap.kind.id] = ap
        return (writable("$(_MEM).Elements{$(ap.jtype)}($(_array_const(ap.kind)), $(routine("set_symbol")))", ap.builds,
                         "C++ gives no way to build one from its elements"), Any[ap.kind], "")
    elseif how == "container"
        node = _container_node(key, entry, ctx)
        node isa NamedTuple || return (nothing, Any[], node)
        # What C++ cannot copy is read where it is, by `RepliBuild.elements`.
        isempty(node.uncopied) ||
            return node.form in _CTR_VALUES ? (nothing, Any[], node.uncopied) :
                   (writable("$(_MEM).Container{$(node.jtype)}($(_container_const(node.kind)))", false,
                             "C++ cannot copy its elements"), copy(node.kinds), "")
        assigns = get(entry, "assigns", false) == true
        return (writable("$(_MEM).Container{$(node.jtype)}($(_container_const(node.kind)))", node.builds && assigns,
                         assigns ? "C++ gives no way to build one from its elements" : "C++ gives it no move assignment"),
                copy(node.kinds), "")
    elseif how == "cell"
        v = merge(Dict{String,Any}("class" => OwnershipUnit.PART_PLAIN), get(entry, "value", Dict{String,Any}()))
        p = _container_part(v, ctx, String[])
        p isa String && return (nothing, Any[], p)
        return ("$(_MEM).Cell{$(p.jtype)}($(repr(String(key))), $(routine("load_symbol")), $(routine("set_symbol")))", Any[], "")
    elseif how == "pointer"
        to = get(entry, "pointee", nothing)
        to isa AbstractDict || return (nothing, Any[], "the build did not describe it")
        found = pointee_struct(String(to["type"]))
        return ("$(_MEM).Pointer{$(found === nothing ? "Cvoid" : found[1])}($(repr(String(to["type"]))), " *
                "$(_MEM).Routine($(repr(String(to["symbol"]))), LIBRARY_PATH))", Any[], "")
    end
    return (nothing, Any[], "the build describes it as a `$how`, which this RepliBuild does not know")
end

"""
    _members_section(records, own_members, ctx, record_abi; pointee_struct, resolve, class_name)
        -> (text, kinds, not_read)

One `RepliBuild.CxxObjects.members(::Type{T})` method per emitted type that has a member
its field does not say everything about (`records`, `_member_record`), in name order:
where each such member is and its form; and ahead of them one `const _RB_MEM_<id>` per
member type the build described (`own_members`, the metadata's `ownership.members`).
`kinds` are the ownership kinds the constants name through their shapes, which `ctx`
collects the arrays and containers of; `not_read` why a member type has no Julia value,
for the report. Empty for metadata from before members were asked
about, and for a library whose records hold plain data alone.

A member gets an entry when it is described; when no one may write it (`const`, a
reference, a record holding one); when C++ does not copy it as bytes, with why the build
has no better answer. In a type with one of those, so do the members that are bytes to
Julia, and in a type that has no fields every member: the runtime has nothing else to go
by there.

A type also gets a `RepliBuild.CxxObjects.member_classes(::Type{T})` method, for
`RepliBuild.memberptr`, naming the members whose field does not say their class: one
held as bytes of a class the module has a name for (`class_name(key)`), and a reference.

A `std::array` (described among `own_members`, or in `own_fixed` where a function names it) or a `std::complex` the module has no
struct for is held as bytes, and is written from its tuple or number (`CxxMembers.Bytes`); so is a
pair or a tuple of plain data (`tuple_of`, the plan of a C type; `CxxMembers.Packed`).
"""
function _members_section(records::AbstractDict, own_members::AbstractDict, ctx::_ContainerContext, record_abi;
                          pointee_struct, resolve, class_name = _ -> nothing, own_fixed = Dict{String,Any}(),
                          tuple_of = _ -> nothing)
    types = get(own_members, "types", Dict{String,Any}())
    version = Int(get(own_members, "version", CxxMembers.CONVENTION))
    served = version in CxxMembers.SERVED
    reasons = Dict{String,String}(String(s["key"]) => String(s["reason"]) for s in get(own_members, "skipped", Any[]) if s isa AbstractDict)
    asked = !isempty(own_members)
    memo = Dict{Tuple{String,Bool},Any}()
    forms = Dict{String,Any}()               # a member type's key => its constant, or why there is none
    consts = Dict{Int,String}()
    kinds = Any[]
    not_read = Dict{String,String}()
    # The constant for a described member, `nothing` for a type nobody asked about, or why.
    function form_of(m)
        c = String(get(m, "c_type", ""))
        nontrivial = get(m, "nontrivial", false) == true
        # (Metadata from before members were asked about says nothing of any.)
        (nontrivial || asked) || return nothing
        k = get!(() -> OwnershipUnit.member_kind(c, record_abi; nontrivial), memo, (c, nontrivial))
        # (A fixed array's field is the wrapper's struct of it, and says it all.)
        (k === nothing || k[1] === :fixed) && return nothing
        key = k[2]
        entry = get(types, key, nothing)
        # (Text beside `std::string` was not asked about before `OwnershipTexts.jl`.)
        k[1] === :chars && !(entry isa AbstractDict) && !haskey(reasons, key) && return nothing
        # What C++ copies as its bytes is them, where it is no cell.
        (entry isa AbstractDict || nontrivial || k[1] === :cell) || return nothing
        entry isa AbstractDict || return get(reasons, key, "the build did not describe its type")
        scope = get(m, "type_scope", nothing)
        ((scope === nothing || scope == get(entry, "scope", nothing)) && Int(get(m, "size", 0)) == Int(get(entry, "size", -1))) ||
            return "another C++ type of this library has the same name, and the build described that one"
        served || return "the library was built by a RepliBuild whose functions for it follow convention $version, and this one " *
                         "serves $(first(CxxMembers.SERVED)) to $(last(CxxMembers.SERVED)). Run RepliBuild.build again"
        return get!(forms, key) do
            (text, ks, why) = _member_form(key, entry, ctx, record_abi; pointee_struct)
            text === nothing && return why
            syms = String[String(get(entry, s, "")) for s in ("set_symbol", "where_symbol", "read_symbol")]
            haskey(entry, "pointee") && push!(syms, String(entry["pointee"]["symbol"]))
            id = parse(Int, match(r"_(\d+)$", first(s for s in syms if !isempty(s))).captures[1])
            consts[id] = text
            append!(kinds, ks)
            return Symbol("_RB_MEM_", id)
        end
    end
    # The tuple or the number a member held as bytes is, or `nothing`.
    function bytes_are(m, size)
        c = JLCSIRGenerator.FunctionGen._strip_top_cv(String(get(m, "c_type", "")))
        k = JLCSIRGenerator.FunctionGen.fixed_array_key(c)
        if k !== nothing
            entry = get(own_fixed, k, get(types, k, nothing))
            (get(m, "nontrivial", false) != true && entry isa AbstractDict && get(entry, "size", -1) == size) || return nothing
            sc = get(entry, "scope", nothing)
            (sc === nothing || sc == get(m, "type_scope", sc)) || return nothing
            plan = _fixed_type_plan(k, Dict{String,Any}(k => entry), ctx.structs; value_struct = ctx.value_struct)
            return plan isa NamedTuple ? plan.jtype : nothing
        end
        scope = get(m, "type_scope", nothing)
        return scope isa AbstractString ? _complex_julia_type(startswith(c, "std::") ? c : "$scope::$c", size) : nothing
    end
    # A record of the standard library's (a pair, what an optional is made of) has what
    # the build described, and nothing is said of the rest of it.
    toolchain = Set{String}(String(_sanitize_cpp_type_name(String(k))) for (k, d) in ctx.structs
                            if d isa AbstractDict && get(d, "toolchain", false) == true)
    unassigned = _readonly_records(ctx.structs)
    io = IOBuffer()
    for T in sort!(collect(String, keys(records)))
        rec = records[T]
        said = false
        entries = Tuple{String,Int,String}[]
        classes = Tuple{String,String}[]
        for (name, ft, m) in rec.members
            (haskey(m, "bit_size") || get(m, "offset", nothing) === nothing || isempty(name)) && continue
            size = Int(get(m, "size", 0))
            F = ft !== nothing ? String(ft) : _member_plain_type(String(get(m, "julia_type", "Any")), resolve)
            named = F !== nothing
            named || (size > 0 ? (F = "NTuple{$size, UInt8}") : continue)
            readonly = get(m, "readonly", nothing)
            let c = _member_class(m, F, readonly == "reference", ctx.structs, class_name, resolve)
                (c === nothing || T in toolchain) || push!(classes, (name, c))
            end
            form = readonly == "reference" ? nothing : form_of(m)
            form isa Symbol || !(T in toolchain) || continue
            # A pair or a tuple the compiler says is copied as its bytes, whatever its other
            # members make of it (libstdc++'s `std::tuple` has a move of its own).
            tp = readonly == "reference" ? nothing : tuple_of(String(get(m, "c_type", "")))
            tp isa NamedTuple && tp.size == size && (F == tp.struct_name || F == "NTuple{$size, UInt8}") || (tp = nothing)
            nontrivial = tp === nothing && get(m, "nontrivial", false) == true
            reader = form isa String ? _string_member_reader(String(get(m, "c_type", "")), size, record_abi) : nothing
            text = if form isa Symbol
                said = true
                String(form)
            elseif reader !== nothing
                # Text the build compiled no writer for: it reads as it did.
                said = true
                "$(_MEM).ReadOnly($(_MEM).Text($(_reader_literal(reader)), $(_MEM).Routine(\"\", LIBRARY_PATH)), $(repr("the build compiled no function that writes it: " * form)))"
            elseif (form isa String || nontrivial) && readonly != "reference"
                said = true
                form isa String && (not_read[String(m["c_type"])] = form)
                why = form isa String ? ", and the wrapper has no Julia value for it: " * form :
                      startswith(F, "NTuple{") ? ", and the wrapper has no Julia value for it" : ". Write its own members, by a longer path"
                "$(_MEM).Object{$F}($(repr("C++ does not copy one as its bytes" * why)))"
            elseif readonly === nothing && !isempty(unassigned) &&
                   _member_record_key(replace(String(get(m, "c_type", "")), r"(?:\[\d*\])+$" => ""), ctx.structs) in unassigned
                said = true
                "$(_MEM).Object{$F}($(repr(_WHY_NO_ASSIGN)))"
            elseif F == "NTuple{$size, UInt8}" && (J = bytes_are(m, size)) !== nothing && J != F
                said = true
                "$(_MEM).Bytes{$J, $F}()"
            elseif tp !== nothing && F != tp.struct_name
                said = true
                "$(_MEM).Packed{$(_tuple_const(tp.id)), $F}()"
            elseif !named
                "$(_MEM).Object{$F}($(repr("the wrapper has no type for a C++ `$(get(m, "c_type", ""))`")))"
            elseif startswith(name, "_vptr") || (rec.form === :fields && readonly === nothing && !occursin(r"^NTuple\{\d+, UInt8\}$", F))
                nothing                                          # the field says it all
            else
                "$(_MEM).Field{$F}()"
            end
            if readonly !== nothing
                said = true
                text = "$(_MEM).ReadOnly($(something(text, "$(_MEM).Field{$F}()")), $(repr(readonly == "reference" ? _WHY_REFERENCE : _WHY_CONST)))"
            end
            text === nothing || push!(entries, (name, _parse_offset(m["offset"]), text))
        end
        allunique(first.(entries)) || continue
        # (A type held as bytes has only what `members` says to go by.)
        if !isempty(classes) && (said || rec.form === :fields)
            println(io, "RepliBuild.CxxObjects.member_classes(::Core.Type{$T}) = Core.NamedTuple{(",
                    join((repr(Symbol(c[1])) for c in classes), ", "), ",)}((", join(last.(classes), ", "), ",))")
        end
        said || continue
        println(io, "RepliBuild.CxxObjects.members(::Core.Type{$T}) = Core.NamedTuple{(", join((repr(Symbol(e[1])) for e in entries), ", "),
                ",)}((")
        for (name, off, text) in entries
            println(io, "    ($off, $text),   # $name")
        end
        println(io, "))")
    end
    body = String(take!(io))
    isempty(body) && return ("", kinds, not_read)
    println(io, "# The members of this library's records that are read and written where the object is, by")
    println(io, "# `RepliBuild.member(x, :name)` and `RepliBuild.setmember!(x, :name, value)`: how each type is, by the")
    println(io, "# functions the build compiled for it, and per record where each member is.")
    for id in sort!(collect(keys(consts)))
        println(io, "const _RB_MEM_$id = ", consts[id])
    end
    println(io, body)
    return (String(take!(io)), kinds, not_read)
end

# What `member_classes` says of a member held as `F`, or `nothing` where its field says it.
function _member_class(m::AbstractDict, F::AbstractString, reference::Bool, structs, class_name, resolve)
    c = replace(String(get(m, "c_type", "")), r"(?:\[\d*\])+$" => "")
    if reference
        c = String(strip(rstrip(c, '&')))
        r = match(r"^Ref\{(.+)\}$", String(get(m, "julia_type", "")))
        P = something(_member_class_name(m, c, structs, class_name),
                      r === nothing ? nothing : _member_plain_type(String(r.captures[1]), resolve), "Core.Cvoid")
        return "RepliBuild.CxxObjects.Refers{$P}"
    end
    n = _member_class_name(m, c, structs, class_name)
    return (n === nothing || n == F || startswith(F, "NTuple{") && endswith(F, ", $n}")) ? nothing : n
end
# The module's name for the class `c`, and only for that class: a type of the same bare
# name in another scope is not it.
function _member_class_name(m::AbstractDict, c::AbstractString, structs, class_name)
    FG = JLCSIRGenerator.FunctionGen
    t = FG._strip_top_cv(String(c))
    (isempty(t) || occursin(r"[*&(\[]", FG._outside_template_args(t))) && return nothing
    # A string's address is untyped: that is what a `std::string` parameter takes.
    CxxClasses.same_name(Symbol(t), :basic_string) && return nothing
    key = _member_record_key(t, structs)
    if key !== nothing
        def = structs[key]
        get(def, "conflict", false) == true && return nothing
        (a, b) = (get(m, "type_scope", nothing), get(def, "scope", nothing))
        (a isa AbstractString && b isa AbstractString && a != b) && return nothing
    end
    return class_name(something(key, t))
end

_parse_offset(o) = o isa Integer ? Int(o) : (s = string(o); startswith(s, "0x") ? parse(Int, s[3:end]; base = 16) : parse(Int, s))

"What the wrap says of members (`_members_section`)."
function _report_members(text::AbstractString, not_read::AbstractDict)
    isempty(text) && return
    n = length(collect(eachmatch(r"^RepliBuild\.CxxObjects\.members\("m, text)))
    println("  wrap: $n type(s) have members read and written where the object is (`RepliBuild.member(x, :name)`, ",
            "`RepliBuild.setmember!(x, :name, value)`), of $(length(collect(eachmatch(r"^const _RB_MEM_"m, text)))) container, string, ",
            "smart pointer and atomic type(s)")
    isempty(not_read) && return
    keys_ = sort!(collect(keys(not_read)))
    println("  wrap: members of $(length(keys_)) type(s) stay bytes, with no Julia value: ",
            join(("$(first(k, 80)) ($(first(not_read[k], 160)))" for k in first(keys_, 4)), "; "), length(keys_) > 4 ? "; …" : "")
    return
end
