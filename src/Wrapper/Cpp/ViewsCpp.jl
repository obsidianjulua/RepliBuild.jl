# ViewsCpp.jl — a Julia vector where a C++ function takes or returns a view of
# elements: `std::span<const T>`, `std::span<T>`, abseil's `Span<T>`, a library's own.
#
# Which types are views is the build's compiler's answer (the metadata's `ownership`,
# `element_views`, `Builder/OwnershipViews.jl`); `RepliBuild.CxxViews` makes and reads one.
# GeneratorCpp calls what is here at the places where it does the same for a list of
# initial values (`_list_plan`), which crosses the same way: a small object over a block of
# elements, by value its bytes as the wrapper's struct, by reference their address. So the
# parameter's spelling (`_list_param_spelling`) and the overload rule
# (`_list_overload_positions`) are the list's, without the tuple.
#
# At the end: a view of characters a function returns, read into a `String`
# (`_text_view_return_plan`). One it takes is GeneratorCpp's `_view_param_plan`.

const _VIEWS = "RepliBuild.CxxViews"

"""
    _elem_view_plan(key, entry, structs; value_struct, enum_name) -> nothing | NamedTuple | String

What the build's compiler said about the view of elements filed under `key`
(`FunctionGen.element_view_key`), as a wrapper acts on it: an array's plan
(`_array_plan_of`: the convention, the shape, the element's Julia type, with the same
refusals) and what is a view's own: `writes`, whether its elements are written through it;
`chars`, whether they are plain `char`s; `extent`, the one length a `span<T, N>` takes, or -1;
`size`, the object's. A `String` is why the wrapper does not carry it.
"""
function _elem_view_plan(key::AbstractString, entry, structs; value_struct = _ -> false, enum_name = (_, _) -> nothing, given::Bool = false)
    (entry isa AbstractDict && get(entry, "view", false) == true) || return nothing
    p = _array_plan_of(key, merge(entry, Dict{String,Any}("view" => false)), structs; value_struct, enum_name, given)
    p isa NamedTuple || return p
    leaf = entry["leaf"]
    return merge(p, (writes = get(entry, "writes", false) == true, chars = !p.text && Int(get(leaf, "kind", 15)) == 13,
                     extent = _view_extent(key), size = p.kind.size))
end

# The length a `span<T, N>` is of, as its name says it: -1 for one of any length, whose `N` is
# the largest `size_t` (or not there). Given another count a fixed one's constructor is undefined.
function _view_extent(key::AbstractString)::Int
    m = match(r"\b[sS]pan<.*,\s*(\d+)[uUlL]*\s*>$"s, String(key))
    m === nothing && return -1
    n = tryparse(UInt128, m.captures[1])
    return (n === nothing || n >= typemax(UInt32)) ? -1 : Int(n)
end

# Whether a call passes or returns the view by value as `ctype`: a plain struct of this module
# with the size the compiler stated.
function _elem_view_struct(plan, ctype::AbstractString, structs, value_struct)::Bool
    def = get(structs, plan.key, nothing)
    return value_struct(String(ctype)) && def isa AbstractDict &&
           JLCSIRGenerator.FunctionGen._parse_num(get(def, "byte_size", nothing)) == plan.size
end

# The line of a body that makes `sym` of parameter `name`, and the argument the call is given.
function _elem_view_setup(sym, plan, by_value::Bool, ctype::AbstractString, name::AbstractString)
    line = "$sym = $(_VIEWS).view_arg($(plan.jtype), $(_array_const(plan.kind)), $(plan.writes), $(plan.chars), " *
           "$(plan.extent), $name)"
    return (line, by_value ? "$(_VIEWS).view_value($ctype, $sym)" : "$(_VIEWS).view_pointer($sym)")
end

"""
    _elem_view_return_pair(julia_name, param_sig, head, call, plan, was; doc_comment, with_struct, within) -> String

The functions for a view of elements returned by value: `<name>`, a Julia vector holding a copy
of the elements it is over; and `<name>_struct`, the wrapper's struct of the view, which is what
`<name>` returned before. `head` is what a body opens with and `call` the expression that makes
the call. The view may be over an argument, so where the call builds its arguments the
elements are copied inside it (`within`, `_within_call`). With `with_struct = false` only
`<name>` is written: the library has a function of the other name.
"""
function _elem_view_return_pair(julia_name::AbstractString, param_sig::AbstractString, head::AbstractString,
                                call::AbstractString, plan, was::AbstractString;
                                doc_comment::AbstractString = "", with_struct::Bool = true,
                                within::Union{Nothing,Function} = nothing)::String
    shown = replace(plan.key, r"[\r\n`]" => " ")
    note = with_struct ? "" :
        "    # The view itself is not offered as `$(julia_name)_struct`: the library has a function of that name.\n"
    read = """
    $doc_comment
    function $julia_name($param_sig)::$(_strings_type(plan))
    $(note)    # The elements the view is over are copied: the library owns them
    $(head)$(_value_return(call, c -> _strings_of(plan, "$(_VIEWS).read_value($(plan.jtype), $(_array_const(plan.kind)), $c)"), within))
    end

    """
    with_struct || return read
    return read * """
    \"\"\"
        $(julia_name)_struct($param_sig) -> $was

    `$julia_name`, with what it returns left as the C++ `$shown` it is: where the library's
    elements are and how many, good for as long as the library keeps them.$(_temporary_address_doc(within))
    \"\"\"
    function $(julia_name)_struct($param_sig)
    $(head)return $call
    end

    """
end

"""
    _report_elem_views(plans, refusals, not_views, text)

The wrap's lines for views of elements: the element types a Julia vector is taken for or read into
(the ones the final `text` names), each type the wrapper does not carry, with why, and the types
the build asked about that its compiler said are none. Silent for a library with none of these.
"""
function _report_elem_views(plans::AbstractDict, refusals::AbstractDict, not_views, text::AbstractString)
    used = sort!(unique(String[p.jtype for (id, p) in plans if occursin(Regex("\\b_RB_ARR_$(id)\\b"), text)]))
    isempty(used) ||
        println("  wrap: C++ views of elements (std::span and the like) take a Julia vector where it is, or come back as a ",
                "copy, as: ", join(first(used, 8), ", "), length(used) > 8 ? ", …" : "")
    for key in sort!(collect(keys(refusals)))
        println("  wrap: ", refusals[key])
    end
    names = sort!(unique(String[String(get(n, "key", "")) for n in not_views if n isa AbstractDict]))
    isempty(names) ||
        println("  wrap: $(length(names)) type(s) that look like a view of elements take no Julia vector as one (the build's ",
                "compiler says each is none, or owns what it holds): ", join(first(names, 6), "; "),
                length(names) > 6 ? "; …" : "")
    return
end

# ── A view of characters a function returns ─────────────────────────────────

"""
    _text_view_return_plan(c_ret, ctype, structs, record_abi; own_views, value_struct) -> nothing | NamedTuple | String

How a view of characters (`std::string_view`, a library's own) a function returns by value
or by `const&` is read into a `String`: `(key, size, symbol, byref)` when the build's compiler
said the type is one and compiled the function that reads it (the metadata's `ownership`,
`views`, filed under `FunctionGen.text_view_key`). By value the call has to return the module's
struct of exactly the view's bytes. `nothing` for anything else. A `String` is what a wrapper
says of a view the library has no reader for: one built before there was one (convention 1).
"""
function _text_view_return_plan(c_ret::AbstractString, ctype::AbstractString, structs, record_abi;
                                own_views, value_struct = _ -> false)
    isempty(own_views) && return nothing
    FG = JLCSIRGenerator.FunctionGen
    key = FG.text_view_key(c_ret, structs, record_abi)
    view = key === nothing ? nothing : get(own_views, key, nothing)
    view isa AbstractDict || return nothing
    size = Int(get(view, "size", 0))
    byref = FG.array_position(String(c_ret)) !== :value
    if !byref
        def = get(structs, key, nothing)
        (value_struct(String(ctype)) && def isa AbstractDict && size > 0 &&
         FG._parse_num(get(def, "byte_size", nothing)) == size) || return nothing
    end
    sym = get(view, "read_symbol", nothing)
    sym isa AbstractString ||
        return "The C++ `$(replace(String(key), r"[\r\n]" => " "))` this returns is a view of characters, and is not read into a " *
               "String: the library was built before RepliBuild compiled a function that reads one. Run RepliBuild.build and " *
               "RepliBuild.wrap again."
    return (key = String(key), size = size, symbol = String(sym), byref = byref)
end

# The expression that reads what `call` (its text) returned. A view may be over what the
# function was given, so it is read while every argument (`names`) is held; a temporary made
# for the call is `_within_call`'s to end after it.
function _text_view_read(plan, call::AbstractString, names, julia_name::AbstractString)
    read = plan.byref ? "RepliBuild.StdStrings.read_view(Base.convert(Ptr{Cvoid}, $call), " :
                        "RepliBuild.StdStrings.read_view_value($call, $(plan.size), "
    held = isempty(names) ? "" : "GC.@preserve $(join(names, " ")) "
    return "$(held)$(read)LIBRARY_PATH, $(repr(plan.symbol)), $(repr(String(julia_name))))"
end

_text_view_sibling(julia_name, plan) = plan.byref ? "$(julia_name)_ptr" : "$(julia_name)_struct"

"""
    _text_view_return_pair(julia_name, param_sig, head, call, names, plan, was; doc_comment, with_sibling, within) -> String

The functions for a view of characters a function returns: `<name>`, a `String` holding a copy
of them (`_text_view_read`, given the parameters' `names`; inside the call where it builds
its arguments, `within`); and what `<name>` returned before, `<name>_struct`, the
wrapper's struct of the view, or for a `const&` `<name>_ptr`, its address. `head` is what a body
opens with and `call` the expression that makes the call. With `with_sibling = false` only
`<name>` is written: the library has a function of the other name.
"""
function _text_view_return_pair(julia_name::AbstractString, param_sig::AbstractString, head::AbstractString,
                                call::AbstractString, names, plan, was::AbstractString;
                                doc_comment::AbstractString = "", with_sibling::Bool = true,
                                within::Union{Nothing,Function} = nothing)::String
    shown = replace(plan.key, r"[\r\n`]" => " ")
    sib = _text_view_sibling(julia_name, plan)
    note = with_sibling ? "" :
        "    # What the call itself returns is not offered as `$sib`: the library has a function of that name.\n"
    doc = replace(_array_return_doc(doc_comment, "String"), "a copy of the C++ array's elements." =>
                  "a copy of the characters of the C++ view.")
    text = """
    $doc
    function $julia_name($param_sig)::String
    $(note)    # The characters are copied: the library owns them
    $(head)$(_value_return(call, c -> _text_view_read(plan, c, names, julia_name), within))
    end

    """
    with_sibling || return text
    what = plan.byref ? "The address of the C++ `$shown` `$julia_name` reads: the library's own object, not a copy." :
                        "`$julia_name`, with what it returns left as the C++ `$shown` it is: where the characters are and how many."
    return text * """
    \"\"\"
        $sib($param_sig) -> $was

    $what
    Good for as long as the library keeps the characters.$(_temporary_address_doc(within))
    \"\"\"
    function $sib($param_sig)
    $(head)return $call
    end

    """
end

# `text`, the definition of `julia_name`, with `note` as its body's first comment.
function _with_view_note(text::AbstractString, julia_name::AbstractString, note)::String
    note isa AbstractString || return String(text)
    at = findfirst("function $julia_name(", text)
    stop = at === nothing ? nothing : findnext('\n', text, last(at))
    return stop === nothing ? String(text) : text[1:stop] * "    # $note\n" * text[nextind(text, stop):end]
end

"The wrap's line for the functions of the final `text` that return a view of characters: how many give a `String`, and how many still give their struct (a library with no reader)."
function _report_text_views(text::AbstractString)
    n = length(collect(eachmatch(r"RepliBuild\.StdStrings\.read_view(?:_value)?\(", text)))
    old = length(collect(eachmatch(r"^    # The C\+\+ `[^`]*` this returns is a view of characters, and is not read"m, text)))
    n > 0 && println("  wrap: $n function(s) that return a C++ view of characters (std::string_view and the like) return a String")
    old > 0 && println("  wrap: $old function(s) return a C++ view of characters as its struct: the library has no function that reads ",
                       "one. Run RepliBuild.build and RepliBuild.wrap again")
    return
end

# ── The members of a view of characters itself ──────────────────────────────

# The view of characters `func` (a row of the metadata's functions) is a member of: its key and
# its `ownership.views` entry, which is there only where the build's compiler said the class is
# one. `nothing` for every other function, whatever its class looks like.
function _view_class(func, structs, record_abi; own_views)
    isempty(own_views) && return nothing
    class = String(get(func, "class", ""))
    isempty(class) && return nothing
    key = JLCSIRGenerator.FunctionGen.text_view_key(class, structs, record_abi)
    view = key === nothing ? nothing : get(own_views, key, nothing)
    return view isa AbstractDict ? (key = String(key), view = view) : nothing
end

_written_parameters(func) = Any[p for p in get(func, "parameters", Any[])
                                if String(get(p, "name", "")) != "this" && get(p, "artificial", false) != true]
_member_name(func) = replace(String(get(func, "name", "")), r"\[abi:[^\]]*\]" => "")

"The members of a view of characters that say where its characters are: read to the view's own end, never to a NUL."
const _VIEW_CHARACTER_MEMBERS = ("data", "begin", "cbegin", "end", "cend", "c_str")

"""
    _view_characters_plan(func, structs, record_abi; own_views) -> nothing | NamedTuple

How the `const char*` a member of a view of characters returns is read: `(key, symbol)`, the
class and the function the build compiled that reads one (`StdStrings.view_characters`). For
`data()` and its kin (`_VIEW_CHARACTER_MEMBERS`) of a class the compiler said is a view
(`_view_class`); `nothing` for anything else, and for a library built before there was a reader.
"""
function _view_characters_plan(func, structs, record_abi; own_views)
    _member_name(func) in _VIEW_CHARACTER_MEMBERS || return nothing
    String(get(get(func, "return_type", Dict()), "julia_type", "")) == "Cstring" || return nothing
    (isempty(_written_parameters(func)) && get(func, "has_object_pointer", nothing) !== false) || return nothing
    v = _view_class(func, structs, record_abi; own_views)
    v === nothing && return nothing
    sym = get(v.view, "read_symbol", nothing)
    return sym isa AbstractString ? (key = v.key, symbol = String(sym)) : nothing
end

"The expression that copies the characters at `ptr`, which a member of the view `receiver` (the call's own argument) returned."
_view_characters_text(plan, receiver::AbstractString, julia_name::AbstractString) =
    "RepliBuild.StdStrings.view_characters(ptr, $receiver, LIBRARY_PATH, $(repr(plan.symbol)), $(repr(String(julia_name))))"

"The members that give an existing view other characters, beside its constructors."
const _VIEW_ASSIGN_MEMBERS = ("operator=", "assign", "set", "reset")

"""
    _view_keeping(func, structs, record_abi; own_views) -> nothing | String

The class, where `func` makes or sets a view of characters: a constructor of a class the
build's compiler said is one (`_view_class`), under any of its names, or its assignment
(`_VIEW_ASSIGN_MEMBERS`). What such a function is given is what the view points at from then on,
so nothing made for the call may be given to it. The compiler's answer about the class is the
evidence; a function of any other class is `_kept_string_positions`' question alone.
"""
function _view_keeping(func, structs, record_abi; own_views)
    v = _view_class(func, structs, record_abi; own_views)
    v === nothing && return nothing
    return _is_stream_keeping_constructor(func) || _member_name(func) in _VIEW_ASSIGN_MEMBERS ? v.key : nothing
end

"""
    _view_kept_text(view, params, param_names, text_params, view_plans, maker_of, julia_name) -> String

The first lines of the body of a function that makes or sets a view of characters (`view`,
`_view_keeping`): one check per parameter whose text goes there as something made for the call.
A string object beside `std::string` (`text_params`; `maker_of` names what makes one that lasts)
takes no Julia string, and characters (`const char*`, another view) no copy of any. The
`std::string` parameters are `_string_setup_text`'s.
"""
function _view_kept_text(view::AbstractString, params, param_names, text_params, view_plans, maker_of, julia_name)::String
    shown = replace(String(view), r"[\r\n]" => " ")
    out = ""
    for (i, p) in enumerate(params)
        c = String(get(p, "c_type", ""))
        t = i <= length(text_params) ? text_params[i] : nothing
        if t !== nothing
            (t.form == "AbstractString" && !t.plan.view && JLCSIRGenerator.FunctionGen.array_position(c) === :const_ref) || continue
            out *= "RepliBuild.StdStrings.kept_by_view($(param_names[i]), $(repr(julia_name)), $(repr(maker_of(t))), $(repr(shown)))\n    "
        elseif (_points_to_plain_char(c) && !_points_to_writable_char(c)) || (i <= length(view_plans) && view_plans[i] !== nothing)
            out *= "RepliBuild.StdStrings.kept_characters($(param_names[i]), $(repr(julia_name)), $(repr(shown)))\n    "
        end
    end
    return out
end

"`_view_kept_text` for the body of a plain call, whose lines stand at four columns and which takes characters alone."
function _view_kept_lines(view::AbstractString, params, param_names, julia_name)::String
    text = _view_kept_text(view, params, param_names, (), (), identity, julia_name)
    return isempty(text) ? "" : "    " * chopsuffix(text, "    ")
end
