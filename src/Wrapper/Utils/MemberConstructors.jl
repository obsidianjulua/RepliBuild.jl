# Wrapper/Utils/MemberConstructors.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# A constructor of a padded struct that takes the library's members alone.

"""
    _member_constructor_chunk(struct_text, members_of, defined_text) -> String

One method `T(a, b)` for each struct of fields in `struct_text` that holds
padding (`struct rename { unsigned id; const char *name; }` is `id`, four
bytes, `name`): the members in order, the padding filled with zeros. Julia's
own constructor takes the padding as an argument and is not touched; this one
is beside it, with fewer arguments. `members_of` names, per struct, the fields
that are the library's members: every other field is padding, whatever either
is called (a C member may be called `_pad_0`).

A struct is left as it is where its name already has a method taking as many
arguments in `defined_text` (the wrapper's structs and functions): a library
function `stat(path, buf)` beside `struct stat`, or the constructor from
bytes. So is a struct of padding alone, whose `T()` exists. The names left out
for a method in the way are printed.
"""
function _member_constructor_chunk(struct_text::AbstractString, members_of::AbstractDict,
                                   defined_text::AbstractString)::String
    (isempty(members_of) || !occursin("::NTuple{", struct_text)) && return ""
    padded = Tuple{String,Vector{Tuple{String,Int}}}[]       # field => its padding bytes, or 0 for a member
    fields_of = _emitted_field_lists(struct_text)
    for name in sort!(String[String(k) for k in keys(members_of)])
        fields = get(fields_of, name, nothing)
        fields === nothing && continue
        plan = Tuple{String,Int}[]
        for (f, t) in fields
            pad = f in members_of[name] ? nothing : match(r"^NTuple\{(\d+), UInt8\}$", t)
            push!(plan, (f, pad === nothing ? 0 : parse(Int, pad.captures[1])))
        end
        given = count(p -> p[2] == 0, plan)
        0 < given < length(plan) && push!(padded, (name, plan))
    end
    isempty(padded) && return ""

    # The arities each name's methods take, read only where the text defines
    # more under the name than the zero-initializer.
    heads = Set{String}(String(m.captures[1]) for m in
                        eachmatch(r"^[ \t]*(?:function[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)\((?!\)[ \t]*$)"m, defined_text))
    taken = Dict{String,Vector{Tuple{Int,Bool}}}()
    if any(p -> first(p) in heads, padded)
        for (sig, _) in _method_definitions(defined_text)
            n = String(first(split(sig, '('; limit = 2)))
            haskey(members_of, n) && push!(get!(taken, n, Tuple{Int,Bool}[]), _signature_arity(sig))
        end
    end

    io = IOBuffer()
    left = String[]
    for (name, plan) in padded
        given = count(p -> p[2] == 0, plan)
        if any(a -> a[1] == given || (a[2] && a[1] <= given), get(taken, name, Tuple{Int,Bool}[]))
            push!(left, name)
            continue
        end
        args, values = String[], String[]
        for (f, pad) in plan
            if pad > 0
                push!(values, "_rb_padding(Base.Val($pad))")
                continue
            end
            a = _argument_name(f, length(args) + 1; taken = args, avoid = (name, "_rb_padding"))
            while a in args
                a *= "_"
            end
            push!(args, a)
            push!(values, a)
        end
        println(io, name, "(", join(args, ", "), ") = ", name, "(", join(values, ", "), ")")
    end
    isempty(left) ||
        println("  wrap: $(length(left)) struct(s) have padding their constructor asks for, since a function of their ",
                "name takes as many arguments as they have members (use the constructor with every field): ",
                join(first(left, 8), ", "), length(left) > 8 ? ", …" : "")
    text = String(take!(io))
    return isempty(text) ? "" : """
    # =============================================================================
    # Structs with padding, from their members alone (the padding is zero). The
    # constructor that takes every field, padding included, is Julia's own.
    # =============================================================================

    _rb_padding(::Base.Val{N}) where {N} = Base.ntuple(_ -> 0x00, Base.Val(N))
    """ * text * "\n"
end
