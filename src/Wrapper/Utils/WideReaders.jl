# Wrapper/Utils/WideReaders.jl - part of `module Wrapper`, included by Wrapper/Utils.jl.
# A record whose members have more types than one Julia function may return.
#
# Julia returns one of several plain-data types with its number among them in a
# byte whose top bit means "boxed". From the 128th type on the number runs into
# that bit: the caller takes another member's type, or reads an address that was
# never written and the process ends (Julia 1.12.7, 1.13.5 and 1.14.0-beta1; in
# plain Julia, with any shape of function that infers as such a Union, its own
# `getfield(x, s)` included). GLM's swizzle vectors have a thousand members of
# as many types (2026-12-31).

"""
    MAX_READER_TYPES

How many types one generated function may return, chosen by a name it is given.
Julia's limit is 127 for every Union a function returns or holds, a caller's
too: with 63, code that reads one of two records still has room for both and a
value of its own.
"""
const MAX_READER_TYPES = 63

# Whether `x` is `s === :name`, for the symbol argument `s`.
_is_name_test(x, s::Symbol) =
    x isa Expr && x.head === :call && length(x.args) == 3 && x.args[1] === :(===) &&
    x.args[2] === s && x.args[3] isa QuoteNode

# A branch as what it reads, not where or under which name: `+ 8` and the tested
# name are cut, so two members read as one type the same way are one entry.
function _read_shape(x, s::Symbol)
    x isa QuoteNode && return x
    x isa Expr || return x
    _is_name_test(x, s) && return true
    args = Any[_read_shape(a, s) for a in x.args if !(a isa LineNumberNode)]
    x.head === :call && x.args[1] === :+ && (args = Any[a isa Integer ? 0 : a for a in args])
    return Expr(x.head, args...)
end

"""
    _reader_types(def, s, fields_of) -> Int

At most how many types the function `def` returns, where its argument `s` is a
name: the different blocks that end in a `return` or in the function's value
(`_read_shape`), and for `getfield(x, s)` the different types of `x`'s fields.
Two branches of one type that read it differently count twice; two of different
types never count once.
"""
function _reader_types(def::Expr, s::Symbol, fields_of)::Int
    shapes = Set{Any}()
    record = _receiver_type(def)
    fields = Set{String}(last(f) for f in get(fields_of, record, ()))
    function value!(v, block)
        v isa Expr && v.head === :call && v.args[1] in (:getfield, :(Base.getfield)) && length(v.args) == 3 &&
            v.args[3] === s && return union!(shapes, fields)
        push!(shapes, _read_shape(Expr(:block, block..., v), s))
    end
    function walk!(x, block, tail)
        if !(x isa Expr)
            tail && x !== nothing && value!(x, block)
        elseif x.head === :return
            value!(x.args[1], block)
        elseif x.head === :block
            stmts = Any[a for a in x.args if !(a isa LineNumberNode)]
            for (i, a) in enumerate(stmts)
                walk!(a, stmts[1:i-1], tail && i == length(stmts))
            end
        elseif x.head in (:if, :elseif)
            foreach(a -> walk!(a, Any[], tail), x.args[2:end])
        elseif x.head in (:&&, :||)
            walk!(x.args[end], Any[], tail)
        elseif x.head in (:let, :for, :while, :try)
            foreach(a -> walk!(a, Any[], tail), x.args)
        elseif x.head === :macrocall && x.args[end] isa Expr && x.args[end].head in (:block, :return)
            walk!(x.args[end], block, tail)
        elseif x.head === :call && x.args[1] in (:error, :throw, :(Base.error), :(Base.throw))
        elseif tail
            value!(x, block)
        end
    end
    walk!(def.args[2], Any[], true)
    return length(shapes)
end

# The type of a definition's first argument, and the name of its `Symbol` one.
function _call_of(def::Expr)
    sig = def.args[1]
    while sig isa Expr && sig.head in (:where, :(::))
        sig = sig.args[1]
    end
    return sig isa Expr && sig.head === :call ? sig : nothing
end
function _receiver_type(def::Expr)::String
    sig = _call_of(def)
    a = sig === nothing || length(sig.args) < 2 ? nothing : sig.args[2]
    return a isa Expr && a.head === :(::) ? string(a.args[end]) : ""
end
function _symbol_argument(def::Expr)::Union{Nothing,Symbol}
    sig = _call_of(def)
    sig === nothing && return nothing
    for a in sig.args[2:end]
        a isa Expr && a.head === :(::) && length(a.args) == 2 && a.args[1] isa Symbol &&
            a.args[2] in (:Symbol, :(Base.Symbol), :(Core.Symbol)) && return a.args[1]
    end
    return nothing
end

"""
    _split_wide_readers(text) -> String

The struct section with every `getproperty` that could return more than
`MAX_READER_TYPES` types written as one method per name, and one added for a
struct of so many field types, whose `getproperty` is otherwise Julia's own
`getfield(x, s)`. `text` is returned as it is when there is none.

    Base.getproperty(x::T, s::Symbol) = _rb_member(x, Base.Val(s))
    function _rb_member(x::T, ::Base.Val{:xy}) ... end

A name written in the source is a constant there, so `v.xy` is a call of the one
method and has its type; a name known only at run time is looked up among the
methods, which Julia infers as `Any` and returns boxed. The bodies are the
branches as the emitters wrote them.

Such a record's `setproperty` is written the same way (`_rb_set_member`). It
always returns the record, so it was never wrong, but a call with the name
written in it had Julia read every branch again for each branch: minutes for 200
members of one union. A struct of so many fields sets one of them in its bytes,
since the copy `_rb_setfield_copy` makes reads its fields through one function
that returns any of them.
"""
function _split_wide_readers(text::AbstractString)::String
    text = String(text)
    getter = r"^function Base\.getproperty\(x::([A-Za-z_][A-Za-z0-9_]*), s::Symbol\)\n"m
    many_fields = _structs_of_many_lines(text)
    (!isempty(many_fields) || count("s === :", text) > MAX_READER_TYPES) || return text

    fields_of = Ref{Any}(nothing)
    fields(name) = (fields_of[] === nothing && (fields_of[] = _emitted_field_lists(text));
                    get(fields_of[], name, Tuple{String,String}[]))
    edits = Tuple{UnitRange{Int},String}[]
    wide, own_reader = String[], Set{String}()
    for m in eachmatch(getter, text)
        name = String(m.captures[1])
        push!(own_reader, name)
        (def, next) = Meta.parse(text, m.offset; raise = false)
        span = m.offset:prevind(text, next)
        (name in many_fields || count("s === :", SubString(text, span)) > MAX_READER_TYPES) || continue
        fields(name)
        (def isa Expr && def.head === :function && _reader_types(def, :s, fields_of[]) > MAX_READER_TYPES) || continue
        methods = _member_methods(name, text[span], fields(name))
        methods === nothing && continue
        push!(edits, (span, methods * "\n\n"))
        push!(wide, name)
    end
    for m in eachmatch(r"^function setproperty\(x::([A-Za-z_][A-Za-z0-9_]*), s::Symbol, v\)\n"m, text)
        m.captures[1] in wide || continue
        (_, next) = Meta.parse(text, m.offset; raise = false)
        span = m.offset:prevind(text, next)
        methods = _member_methods(String(m.captures[1]), text[span], (); setter = true)
        methods === nothing || push!(edits, (span, methods * "\n\n"))
    end
    io = IOBuffer()
    at = 1
    for (span, methods) in sort!(edits; by = e -> first(e[1]))
        print(io, SubString(text, at, prevind(text, first(span))), methods)
        at = last(span) + 1
    end
    print(io, SubString(text, at))
    for name in sort!(collect(many_fields))
        length(Set(last.(fields(name)))) > MAX_READER_TYPES || continue
        if !(name in own_reader)
            println(io, "\n", _member_methods(name, "function Base.getproperty(x::$name, s::Symbol)\n    return getfield(x, s)\nend", fields(name)))
            push!(wide, name)
        end
        occursin("function _rb_setfield_copy(", text) && println(io, """

        # One field set in the struct's bytes.
        function _rb_setfield_copy(x::$name, s::Symbol, v)
            i = Base.fieldindex($name, s, false)
            i == 0 && Base.error("type ", $name, " has no settable field ", s)
            ft = Base.fieldtype($name, i)
            r = Ref{$name}(x)
            GC.@preserve r unsafe_store!(Ptr{ft}(Base.unsafe_convert(Ptr{Cvoid}, r) + Base.fieldoffset($name, i)), Base.convert(ft, v))
            return r[]
        end""")
    end
    isempty(wide) && return text
    println("  wrap: $(length(wide)) struct(s) have members of more than $MAX_READER_TYPES types and read each through a ",
            "method of its own (`x.name` as before; `getproperty(x, name)` with a computed name is looked up at run time): ",
            join(first(wide, 8), ", "), length(wide) > 8 ? ", …" : "")
    return String(take!(io))
end

# The structs with more than `MAX_READER_TYPES` field lines, read off the text.
function _structs_of_many_lines(text::String)::Set{String}
    out = Set{String}()
    name, n = "", 0
    for line in eachline(IOBuffer(text))
        if startswith(line, "struct ")
            name, n = String(strip(line[8:end])), 0
        elseif line == "end"
            n > MAX_READER_TYPES && push!(out, name)
            name, n = "", 0
        elseif name != "" && occursin("::", line)
            n += 1
        end
    end
    return out
end

# One `getproperty` as methods by name, or one `setproperty` (`setter`); `nothing`
# for a body of another shape than the emitters write: tests of `s`, then what
# every other name gives.
function _member_methods(name::String, def::String, fields; setter::Bool = false)::Union{Nothing,String}
    def = String(rstrip(def))
    body = def[nextind(def, findfirst('\n', def)):prevind(def, findlast("\nend", def)[1])]
    f, value = setter ? ("_rb_set_member", ", v") : ("_rb_member", "")
    L = setter ? ["function setproperty(x::$name, s::Symbol, v)::$name", "    return $f(x, Base.Val(s), v)", "end"] :
        ["# More members' types than one function may return: a method for each name.",
         "Base.getproperty(x::$name, s::Symbol) = $f(x, Base.Val(s))"]
    # The record's own members, by their methods: through `getproperty` again
    # Julia meets the function it is inferring, and gives up on the type.
    own(line) = replace(line, r"(?<![.\w])getproperty\(x, :([^\s(),]+)\)" => s"_rb_member(x, Base.Val(:\1))",
                        r"(?<![.\w])setproperty\(x, :([^\s(),]+), " => s"_rb_set_member(x, Base.Val(:\1), ")
    seen = Set{String}()
    method!(n, lines) = n in seen || (push!(seen, n);
        push!(L, "function $f(x::$name, ::Base.Val{:$n}$value)", own.(lines)..., "end"))
    rest!(lines) = push!(L, "function $f(x::$name, ::Base.Val{s}$value) where {s}", own.(lines)..., "end")

    # A byte blob's writes: one chain of tests around which the bytes are copied.
    chain = setter ? match(r"^(    buf = [^\n]*\n    GC\.@preserve buf begin\n        p = [^\n]*\n)(        if s === :.*?)^        else\n[ ]*([^\n]*)\n        end\n(    end\n    return [^\n]*)\z"ms, body) : nothing
    if chain !== nothing
        body = body[1:prevind(body, chain.offset)]
    end
    at, last_ = 1, nothing
    while at <= ncodeunits(body)
        (x, next) = Meta.parse(body, at; raise = false)
        source = String(strip(body[at:prevind(body, next)]))
        at = next
        x === nothing && continue
        last_ === nothing || return nothing            # a statement after the last word
        if x isa Expr && x.head === :&& && _is_name_test(x.args[1], :s) && x.args[2] isa Expr
            n, act = string(x.args[1].args[3].value), x.args[2]
            if act.head === :return
                method!(n, ["    " * source[first(findfirst("return", source)):end]])
            elseif act.head === :(=) && act.args[1] === :s && act.args[2] isa QuoteNode
                method!(n, ["    return $f(x, Base.Val(:$(act.args[2].value))$value)"])
            else
                return nothing
            end
        elseif x isa Expr && x.head === :if && length(x.args) == 2 && _is_name_test(x.args[1], :s)
            lines = split(source, '\n')
            (length(lines) > 2 && strip(last(lines)) == "end" && occursin(r"^if s === :\S+\s*(?:#.*)?$", first(lines))) || return nothing
            method!(string(x.args[1].args[3].value), lines[2:end-1])
        else
            last_ = source
            if x isa Expr && x.head === :return && x.args[1] == :(getfield(x, s))
                foreach(g -> method!(first(g), ["    return getfield(x, :$(first(g)))"]), fields)
            end
        end
    end
    if chain !== nothing
        last_ === nothing || return nothing
        (before, writes, last_, after) = chain.captures
        tests = collect(eachmatch(r"^        (?:else)?if s === :(\S+)\n"m, writes))
        for (i, t) in enumerate(tests)
            stop = i == length(tests) ? ncodeunits(writes) : prevind(writes, tests[i+1].offset)
            method!(String(t.captures[1]), [chomp(before), chomp(writes[t.offset+ncodeunits(t.match):stop]), after])
        end
    end
    last_ === nothing && return nothing
    rest!(["    " * last_])
    return join(L, "\n")
end

"""
    _assert_no_wide_readers(wrapper_content, module_name)

Refuse a wrapper with a function that takes a name and could return more than
`MAX_READER_TYPES` types by it (`_reader_types`): past 127 Julia gives the caller
another type's value or ends the process, with no error. `setproperty` is not
asked, since it returns the record it was given.
"""
function _assert_no_wide_readers(wrapper_content::AbstractString, module_name::AbstractString)
    ex = try
        Meta.parseall(wrapper_content)
    catch
        return nothing                      # `_assert_wrapper_parses` owns this
    end
    fields_of = Ref{Any}(nothing)
    offenders = String[]
    line = Ref(0)
    function visit(x)
        x isa LineNumberNode && (line[] = x.line; return)
        x isa Expr || return
        if x.head in (:toplevel, :module, :block, :macrocall)
            foreach(visit, x.args)
        elseif x.head === :function && length(x.args) == 2 || x.head === :(=) && _is_method_target(x.args[1])
            s = _symbol_argument(x)
            s === nothing && return
            sig = _call_of(x)
            sig.args[1] === :setproperty && return
            fields_of[] === nothing && (fields_of[] = _emitted_field_lists(wrapper_content))
            n = _reader_types(x, s, fields_of[])
            n > MAX_READER_TYPES && push!(offenders, "  `$(sig)` at line $(line[]): up to $n types")
        end
    end
    visit(ex)
    isempty(offenders) && return nothing
    error("""
    Refusing to write wrapper '$module_name': $(length(offenders)) function(s) return \
    one of more than $MAX_READER_TYPES types by the name they are given.

    $(join(first(offenders, 15), "\n"))$(length(offenders) > 15 ? "\n  … and $(length(offenders) - 15) more" : "")

    From 128 plain-data types on, Julia returns another type's value or ends the \
    process, with no error. Write one method per name instead, as \
    `_split_wide_readers` does for `getproperty`.
    """)
end
