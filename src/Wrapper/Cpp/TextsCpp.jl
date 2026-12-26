# TextsCpp.jl — a Julia string where a C++ function takes or returns text that is no
# `std::string`, a `Ref` of one where it writes a string, and a vector of strings where it
# takes or returns an array of views of characters: what the generator decides and writes.
#
# The build's compiler said which types are text and how their characters are encoded (the
# metadata's `ownership.texts`, `Builder/OwnershipTexts.jl`); `RepliBuild.CxxTexts` is what
# the text calls. A string becomes an object like any the wrapper holds, and then goes the
# way a held object goes at that position, so nothing here knows how a position takes one.

const _TXT = "RepliBuild.CxxTexts"
const _STRING_REF = "Base.RefValue{<:AbstractString}"

"""
    _text_type_plan(key, entry, structs, record_abi; value_struct) -> nothing | NamedTuple | String

What a wrapper does with the type the build's compiler said is text, filed under `key`
(`FunctionGen.text_key`): its ownership `kind`, the size of a character (`unit`), whether it
is a `view`, whether one can be built (`builds`), whether it is the standard library's
(`std`), and `T`, the Julia type an object of it is held as. A `String` is why a wrapper
does not carry it.
"""
function _text_type_plan(key::AbstractString, entry, structs, record_abi; value_struct = _ -> false)
    entry isa AbstractDict || return nothing
    kind = _kind_from_facts(key, entry)
    kind === nothing && return nothing
    no(why) = "C++ `$(replace(String(key), r"[\r\n]" => " "))` takes no Julia string and is not read into one: $why"
    version = Int(get(entry, "version", 0))
    version in CxxTexts.SERVED ||
        return no("the library was built by a RepliBuild whose functions for it follow convention $version, and this one serves " *
                  "$(first(CxxTexts.SERVED)) to $(last(CxxTexts.SERVED)). Run RepliBuild.build again")
    (kind.size > 0 && kind.align <= 16) ||
        return no("an object of $(kind.size) byte(s) aligned to $(kind.align) is not one the wrapper holds")
    jn = String(_sanitize_cpp_type_name(String(key)))
    laid = value_struct(jn) && JLCSIRGenerator.FunctionGen._parse_num(get(get(structs, key, Dict()), "byte_size", nothing)) == kind.size
    return (key = String(key), kind = kind, unit = Int(entry["unit"]), view = get(entry, "view", false) == true,
            builds = get(entry, "builds", false) == true, version = version, laid = laid,
            std = JLCSIRGenerator.FunctionGen.std_text_key(key, structs, record_abi) !== nothing,
            T = laid ? jn : "NTuple{$(kind.size), UInt8}",
            make_symbol = String(get(entry, "make_symbol", "")), read_symbol = String(get(entry, "read_symbol", "")))
end

"The wrapper's constant for a type of text (`_text_chunk` defines the ones its text names)."
_text_const(plan) = "_RB_TXT_$(plan.kind.id)"

"The expression of the runtime's description of a type of text."
_text_expr(plan) = "$(_TXT).Text($(_ownership_const(plan.kind)), $(plan.version), $(plan.unit), $(repr(plan.make_symbol)), " *
                   "$(repr(plan.read_symbol)), LIBRARY_PATH)"

"""
    _string_out_plan(c_type, record_abi; own_types, own_skipped) -> nothing | (plan, reader)

What a `std::string&`, which the function may write, does with a `Ref` of a Julia string:
the plan a `std::string` parameter is built by (`_string_param_plan`) and how what the
function left is read. `nothing` for any other type or position, and where the wrapper can
do one of the two alone.
"""
function _string_out_plan(c_type::AbstractString, record_abi; own_types = _NO_STRING_OWN, own_skipped = _NO_STRING_OWN)
    FG = JLCSIRGenerator.FunctionGen
    (occursin("basic_string<", c_type) && FG.array_position(String(c_type)) === :ref) || return nothing
    t = FG._unreferenced(c_type)
    t === nothing && return nothing
    plan = _string_param_plan(t, record_abi; own_types, own_skipped)
    plan isa Tuple || return nothing
    reader = StdStrings.string_reader(record_abi[plan[1]]["string_layout"])
    return reader isa StdStrings.Reader ? (plan = plan, reader = reader) : nothing
end

"A position's Julia type with one more form beside what it took. `Any` stays `Any`. The function loop and the overload prediction both spell it through this."
_with_text_form(spelled::AbstractString, form::AbstractString) = spelled == "Any" ? "Any" : "Union{$form, $spelled}"

# Whether a parameter that is no text plan's takes a Julia string today, or may: characters,
# bytes and untyped memory behind a pointer, a `std::string`. (GeneratorCpp asks about a
# view of characters, a stream and a container itself.)
function _took_text(c_type::AbstractString, ctype::AbstractString, structs, record_abi)::Bool
    FG = JLCSIRGenerator.FunctionGen
    c = String(c_type)
    ctype == "Any" && return true
    (occursin(r"^(?:Cstring|(?:Ptr|Ref)\{(?:Cvoid|UInt8|Int8|Cchar|Cuchar)\})$", ctype) &&
     occursin(r"\*\s*(?:const\s*)?&?$", FG._outside_template_args(c))) && return true
    occursin("basic_string<char", c) && FG.array_key(c) === nothing && FG.container_key(c, record_abi) === nothing &&
        FG.list_key(c) === nothing && FG.element_view_key(c, structs, record_abi) === nothing && return true
    return false
end

"""
    _text_positions(functions, struct_types, at, took) -> Dict{Tuple{String,Int},NamedTuple}

The parameters that take a Julia string as text (`form` is `AbstractString`), or a `Ref` of
one the function writes, by the function's symbol and the parameter's place in its metadata:
`at(p)` is what one would do there, `(form, key, …)`, or `nothing`.

No call that reached a function before may be taken from it, and none may have two methods
to choose from. So where another C++ function has the Julia name and as many arguments (a
receiver counted), one that takes strings takes none at an argument where the other already
does (`took(p, symbol, place)`: `f(const std::string&)`, `f(const char*)`, `f(std::istream&)`),
and none where the other is text of another type, which C++ would not choose between either.
Two functions that take the same type there the same way are not told apart by it.
"""
function _text_positions(functions, struct_types, at, took)
    out = Dict{Tuple{String,Int},NamedTuple}()
    for f in functions
        get(f, "is_vararg", false) == true && continue
        for (i, p) in enumerate(get(f, "parameters", Any[]))
            t = at(p)
            t === nothing || (out[(String(get(f, "mangled", get(f, "name", ""))), i)] = t)
        end
    end
    isempty(out) && return out
    refused = Set{Tuple{String,Int}}()
    for (n, members) in _overload_sets(functions, struct_types), j in 1:n, (m, skip, _) in members
        t = get(out, (m, j - skip), nothing)
        t === nothing && continue
        any(members) do (o, oskip, ps)
            o == m && return false
            q = get(out, (o, j - oskip), nothing)
            q === nothing || return !(q.key == t.key && q.form == t.form) && (q.form == t.form || q.key == t.key)
            return t.form == "AbstractString" && took(ps[j], o, j - oskip)
        end && push!(refused, (m, j - skip))
    end
    foreach(k -> delete!(out, k), refused)
    return out
end

"""
    _text_setup_text(text_params, params, param_names, param_types, own_plans, julia_name; maker_of)
        -> (setup, syms, given, outs)

The lines a body runs before the call for its text parameters (`text_params`, one entry per
parameter: `nothing` or what `_text_positions` gives): `_rb_uN` is what was made of the
argument, or the argument as it came. `given[N]` is what goes on in the argument's place to
where the position converts it, and `outs` the ones the function writes. In a constructor
(`maker_of` is a function of a parameter's entry) one the function writes takes no `Ref`,
which the object would outlive: `maker_of` names what makes a string that lasts.
"""
function _text_setup_text(text_params, params, param_names, param_types, own_plans, julia_name;
                          maker_of::Union{Nothing,Function} = nothing)
    setup = ""
    syms = String[]
    outs = String[]
    given = Dict{Int,String}()
    for (i, t) in enumerate(text_params)
        t === nothing && continue
        sym = "_rb_u$(i)"
        push!(syms, sym)
        name = param_names[i]
        maker_of !== nothing && t.form == _STRING_REF &&
            (setup = "$(_TXT).kept_ref($name, $(repr(julia_name)), $(repr(maker_of(t))))\n    " * setup)
        if t.out !== nothing
            (_, bytes, ctor, alloc, dtor) = t.out.plan
            built = alloc === nothing ? "RepliBuild.StdStrings.Builder($(repr(ctor))), false" : "$(repr(ctor)), $(alloc)"
            setup *= "$sym = $(_TXT).string_inout($name, $bytes, LIBRARY_PATH, $built, $(repr(dtor)), $(_reader_literal(t.out.reader)), " *
                     "$(repr(julia_name)))\n    "
            push!(outs, sym)
            given[i] = "$(_TXT).given($sym)"
            continue
        end
        by_value = JLCSIRGenerator.FunctionGen.array_position(String(get(params[i], "c_type", ""))) === :value
        # By value the object is of the type the position's own conversion takes.
        T = by_value && own_plans[i] isa Tuple && own_plans[i][1] === :address ? "NTuple{$(t.plan.kind.size), UInt8}" :
            by_value ? param_types[i] : t.plan.T
        if t.form == _STRING_REF
            setup *= "$sym = $(_TXT).text_inout($T, $(_text_const(t.plan)), $name, $(repr(julia_name)))\n    "
            push!(outs, sym)
        else
            setup *= "$sym = $(_TXT).text_arg($T, $(_text_const(t.plan)), $name)\n    "
        end
        given[i] = !by_value ? "$(_TXT).given($sym)" : t.plan.view ? "$(_TXT).view_value($sym)" : "$(_TXT).taken($sym)"
    end
    return (setup, syms, given, outs)
end

"""
    _text_return_pair(julia_name, param_sig, comment, head, call, plan; doc_comment, held, with_sibling, within) -> String

The functions for text a function returns: `<name>`, a `String`; and what `<name>` returned
before, which no function reads: by value (`held`, its body and type) the C++ object,
`<name>_held`; by `const&` its address, `<name>_ptr`. `read` is `<name>`'s body for a return by
value. With `with_sibling = false` only `<name>` is written.
"""
function _text_return_pair(julia_name::AbstractString, param_sig::AbstractString, comment::AbstractString, head::AbstractString,
                           call::AbstractString, plan; doc_comment::AbstractString = "", read = nothing, held = nothing,
                           held_type::AbstractString = "", with_sibling::Bool = true, within::Union{Nothing,Function} = nothing)::String
    shown = replace(plan.key, r"[\r\n`]" => " ")
    doc = replace(_array_return_doc(doc_comment, "String"), "a copy of the C++ array's elements." => "a copy of the C++ object's text.")
    body = read !== nothing ? read :
        _reference_body(head, call, "$julia_name: the library returned a null reference where a C++ `$shown` was expected.",
                        "$(_TXT).read($(_text_const(plan)), ptr)", within)
    text = """
    $doc
    function $julia_name($param_sig)::String
        $comment
    $body
    end

    """
    with_sibling || return text
    read === nothing && return text * """
    \"\"\"
        $(julia_name)_ptr($param_sig) -> Ptr

    The address of the C++ `$shown` `$julia_name` reads: the library's own object, not a
    copy. It is good for as long as the library keeps the object.$(_temporary_address_doc(within))
    \"\"\"
    function $(julia_name)_ptr($param_sig)
    $(head)return $call
    end

    """
    return text * """
    \"\"\"
        $(julia_name)_held($param_sig) -> $held_type

    `$julia_name`, with what it returns left as the C++ `$shown` it is: the object, held
    where C++ built it, to pass on. `String(x)` copies its text out. Its destructor runs when
    Julia collects it, or at `RepliBuild.release!(x)`.
    \"\"\"
    function $(julia_name)_held($param_sig)
        $comment
    $held
    end

    """
end

"""
    _text_chunk(text, plans) -> String

One `const _RB_TXT_<id> = RepliBuild.CxxTexts.Text(…)` per type of text the FINAL text names,
in id order, after the ownership kinds it names (`_ownership_kind_chunk`, which must see
this chunk). An object of one that Julia holds then reads as a `String`.
"""
function _text_chunk(text::AbstractString, plans::AbstractDict)
    ids = Set{Int}(parse(Int, m.captures[1]) for m in eachmatch(r"\b_RB_TXT_(\d+)\b", text))
    isempty(ids) && return ""
    io = IOBuffer()
    println(io, "# The C++ types of text this wrapper takes a Julia string for or reads into one: the size of a character,")
    println(io, "# and the functions the build compiled that build and read one (found in the library at first use).")
    for p in sort!(Any[p for p in values(plans) if p isa NamedTuple && p.kind.id in ids]; by = p -> p.kind.id)
        println(io, "const $(_text_const(p)) = $(_TXT).is_text!($(_text_expr(p)))")
    end
    println(io)
    return String(take!(io))
end

const _TEXT_MAKERS = Dict("wchar_t" => "std_wstring", "char8_t" => "std_u8string", "char16_t" => "std_u16string", "char32_t" => "std_u32string")

"""
    _text_makers(plans, taken) -> Vector

The makers of a module: `(name, plan)` for each type of text that owns its characters and
can be built. `std_wstring` and its kin, `std_filesystem_path`; a string with an allocator of
its own is `std_wstring_<its Julia name>`, a class of the library's `make_<its Julia name>`; a
name in `taken` is passed over for `make_<name>`.
"""
function _text_makers(plans::AbstractDict, taken)
    used = Set{String}(taken)
    out = Any[]
    for p in sort!(Any[p for p in values(plans) if p isa NamedTuple && p.builds && !p.view]; by = p -> p.key)
        jn = String(_sanitize_cpp_type_name(p.key))
        m = match(r"^basic_string<(\w+), std::(?:__\w+::)?char_traits<\w+>, std::(?:__\w+::)?allocator<\w+> ?>$", p.key)
        w = match(r"^basic_string<(\w+)", p.key)
        name = m !== nothing ? _TEXT_MAKERS[m.captures[1]] : w !== nothing ? _TEXT_MAKERS[w.captures[1]] * "_" * jn :
               p.std ? "std_filesystem_path" : "make_" * jn
        while name in used
            name = "make_" * name
        end
        push!(used, name)
        push!(out, (name = name, plan = p))
    end
    return out
end

"The function a module makes text that lasts with (`_text_makers`)."
function _text_maker_chunk(m)::String
    shown = (m.plan.std && !startswith(m.plan.key, "std::") ? (m.plan.key == "path" ? "std::filesystem::" : "std::") : "") *
            replace(m.plan.key, r"[\r\n`]" => " ")
    return """
    \"\"\"
        $(m.name)(text) -> $(_OWNED){$(m.plan.T)}

    A C++ `$shown` holding a copy of `text`, which lasts until Julia collects it or
    `RepliBuild.release!(s)` ends it. Pass it where a function keeps what it is given, or
    writes it: it goes as the object itself. `String(s)` copies its text out.
    \"\"\"
    $(m.name)(text::AbstractString) = $(_TXT).lasting($(m.plan.T), $(_text_const(m.plan)), text)

    """
end

"What the wrap says of text (`_text_positions`, `_text_type_plan`)."
function _report_texts(plans::AbstractDict, refusals::AbstractDict, not_texts, makers, text::AbstractString)
    used = sort!(unique(String[p.key for p in values(plans) if p isa NamedTuple && occursin(Regex("\\b_RB_TXT_$(p.kind.id)\\b"), text)]))
    isempty(used) ||
        println("  wrap: $(length(used)) C++ type(s) of text beside std::string take a Julia string, or come back as one: ",
                join(first(used, 6), "; "), length(used) > 6 ? "; …" : "",
                isempty(makers) ? "" : " (made to last by " * join((m.name for m in first(makers, 6)), ", ") * ")")
    n = length(collect(eachmatch(r"RepliBuild\.CxxTexts\.string_inout\(", text)))
    n > 0 && println("  wrap: $n std::string& parameter(s) the function may write take a Ref of a Julia string, which holds the text it left")
    for key in sort!(collect(keys(refusals)))
        println("  wrap: ", refusals[key])
    end
    names = sort!(unique(String[String(get(n, "key", "")) for n in not_texts if n isa AbstractDict]))
    isempty(names) ||
        println("  wrap: $(length(names)) type(s) that look like text take no Julia string (the build's compiler says each is none): ",
                join(first(names, 6), "; "), length(names) > 6 ? "; …" : "")
    return
end

# ── Arrays, views of elements and lists whose elements are views of characters ──

"How the views of characters an element table entry (`leaf`, `elem`) describes are made and read (its `views`), or `nothing`."
function _views_of(leaf)
    v = leaf isa AbstractDict ? get(leaf, "views", nothing) : nothing
    (v isa AbstractDict && Int(get(v, "version", 0)) in CxxTexts.SERVED) || return nothing
    many = String(v["many_symbol"])
    return (id = parse(Int, match(r"_(\d+)$", many).captures[1]), version = Int(v["version"]), unit = Int(v["unit"]), size = Int(v["size"]),
            many_symbol = many, scan_symbol = String(v["scan_symbol"]))
end
_has_views(plan) = plan isa NamedTuple && hasproperty(plan, :views) && plan.views !== nothing
_views_const(plan) = "_RB_TXTS_$(plan.views.id)"

"The Julia type a return of `plan` has, and `read`, the expression that makes it from what an array's reader gives."
_strings_type(plan) = _has_views(plan) ? replace(plan.jtype, plan.elem => "String") : plan.jtype
_strings_of(plan, read::AbstractString) = _has_views(plan) ? "$(_TXT).strings($(_views_const(plan)), $read)" : String(read)

"""
    _views_setup_text(plans, param_names) -> (setup, syms, names)

The lines a body runs first for the parameters whose elements are views of characters
(`plans`, `(index, plan, Julia type)`): Julia strings become views over them
(`CxxTexts.views_arg`). `names` is `param_names` with what goes on in each one's place.
"""
function _views_setup_text(plans, param_names)
    setup = ""
    syms = String[]
    names = copy(param_names)
    for (i, plan, J) in plans
        sym = "_rb_e$(i)"
        setup *= "$sym = $(_TXT).views_arg($J, $(_views_const(plan)), $(param_names[i]))\n    "
        push!(syms, sym)
        names[i] = "$(_TXT).views_given($sym)"
    end
    return (setup, syms, names)
end

"One `const _RB_TXTS_<id> = RepliBuild.CxxTexts.Views(…)` per such element type the FINAL text names, in id order."
function _views_chunk(text::AbstractString, plans)
    found = Dict{Int,Any}(p.views.id => p for p in plans if _has_views(p))
    ids = sort!(unique(Int[parse(Int, m.captures[1]) for m in eachmatch(r"\b_RB_TXTS_(\d+)\b", text)]))
    isempty(ids) && return ""
    io = IOBuffer()
    println(io, "# The views of characters an array, a view or a list holds: how many are made over Julia strings, and read.")
    for id in ids
        p = found[id]
        println(io, "const _RB_TXTS_$id = $(_TXT).Views($(repr(p.key)), $(p.views.version), $(p.views.unit), $(p.views.size), ",
                "$(repr(p.views.many_symbol)), $(repr(p.views.scan_symbol)), LIBRARY_PATH)")
    end
    println(io)
    return String(take!(io))
end
