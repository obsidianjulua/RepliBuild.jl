# =============================================================================
# A closure the build runs in several threads writes to no variable of the
# function around it (2026-12-31)
#
# The generated units judge headers in parallel: one compile per header, each
# made by a closure of the unit's `generate` function. In Julia a closure that
# assigns a name its enclosing function also assigns shares that ONE variable
# with it, and so with every thread running the closure. The ownership unit's
# `definitions_of` wrote `(ok, _) = …`, `generate` has an `ok` of its own
# further down, and a header was judged by whichever thread's compile finished
# last: the Hub's GLM lost `std::vector<vec3>`, `std::array<vec2, 3>` and
# `std::string` on some builds and not on others (8 of 20 runs of the
# reproduction on 8 threads, none on 1). The defect was in registered 5.1.0.
#
# No run shows it reliably, so the rule is held on the parsed source: for each
# unit's function, every closure that can run inside a threaded loop, directly
# or through another closure, assigns only names that are its own (a
# parameter, a `local`, a loop variable) or that the enclosing function never
# assigns.
# =============================================================================

using Test
using RepliBuild
isdefined(@__MODULE__, :TestSupport) || include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

module _ThreadedClosures

const SRC = joinpath(pkgdir(Main.RepliBuild), "src")

# Calls that run their function argument in several threads at once.
const PARALLEL_CALLS = (:_UnitBlock, :_defining_headers_in_block, :_each_verdict, :_alone_verdicts,
                        :_settle_include_block, :_append_headers!, :_unit_block!)

_isclosure(e) = e isa Expr && (e.head === :function || e.head === :(->) || e.head === :do ||
                               (e.head === :(=) && e.args[1] isa Expr && e.args[1].head in (:call, :where)))

function _signature(e::Expr)
    e.head === :do && return e.args[2].args[1]
    s = e.args[1]
    while s isa Expr && s.head in (:where, :(::)); s = s.args[1]; end
    return s
end
_body(e::Expr) = e.head === :do ? e.args[2].args[2] : e.args[2]
function _name(e::Expr)
    e.head in (:(->), :do) && return nothing
    s = _signature(e)
    return s isa Expr && s.head === :call && s.args[1] isa Symbol ? s.args[1] : s isa Symbol ? s : nothing
end

function _bound!(out::Set{Symbol}, x)
    if x isa Symbol
        push!(out, x)
    elseif x isa Expr && x.head in (:tuple, :parameters, :call, :block)
        foreach(a -> _bound!(out, a), x.head === :call ? x.args[2:end] : x.args)
    elseif x isa Expr && x.head in (:(::), :kw, :(...), :(=))
        _bound!(out, x.args[1])
    end
    return out
end
_params(e::Expr) = _bound!(Set{Symbol}(), _signature(e))

"""
What `body` assigns, without going into closures inside it: `assigned` (minus
loop and `let` variables, which are new in their block), the names declared
`local`, the closures found, and whether a threaded loop is inside. With
`scoped = true` an assignment inside a `for`, `while`, `try` or `let` block is
left out as well: such a block is a scope of its own in the enclosing
function, and a closure defined outside it does not see its variables.
"""
function _scan(body; scoped::Bool = false)
    assigned = Set{Symbol}(); locals = Set{Symbol}(); inner = Expr[]; threaded = Ref(false)
    function walk(x, depth)
        x isa Expr || return
        if _isclosure(x)
            push!(inner, x)
            return
        end
        if x.head === :macrocall && any(a -> a === Symbol("@threads") || a === Symbol("@spawn") ||
                                             (a isa Expr && a.head === :. && a.args[end] isa QuoteNode &&
                                              a.args[end].value in (Symbol("@threads"), Symbol("@spawn"))), x.args[1:1])
            threaded[] = true
        end
        if x.head === :local
            for a in x.args
                _bound!(locals, a isa Expr && a.head === :(=) ? a.args[1] : a)
            end
        end
        if x.head in (:for, :while, :try, :let, :generator, :comprehension, :typed_comprehension)
            hidden = Set{Symbol}()
            if x.head === :for || x.head === :let
                _bound!(hidden, x.args[1])
            elseif x.head === :generator
                foreach(a -> _bound!(hidden, a), x.args[2:end])
            end
            before = copy(assigned)
            foreach(a -> walk(a, depth + 1), x.head in (:for, :let) ? x.args[2:end] : x.args)
            added = setdiff(assigned, before)
            scoped ? setdiff!(assigned, added) : setdiff!(assigned, intersect(added, hidden))
            return
        end
        if x.head in (:(=), :(+=), :(-=), :(*=), :(|=), :(&=), :(.=))
            x.head === :(.=) || _bound!(assigned, x.args[1])
        end
        foreach(a -> walk(a, depth), x.args)
    end
    walk(body, 0)
    delete!(assigned, :_)
    return (; assigned, locals, inner, threaded = threaded[])
end

_symbols!(out::Set{Symbol}, x) = (x isa Symbol ? push!(out, x) : x isa Expr ? foreach(a -> _symbols!(out, a), x.args) : nothing; out)

"The top-level function `name` of the source `text`, as parsed."
function function_named(text::AbstractString, name::Symbol)
    found = Expr[]
    function top(e)
        e isa Expr || return
        e.head === :module && return foreach(top, e.args[3].args)
        e.head in (:toplevel, :block, :macrocall, :const, :global) && return foreach(top, e.args)
        (_isclosure(e) && _name(e) === name && _body(e) isa Expr && length(_body(e).args) > 8) && push!(found, e)
    end
    top(Meta.parseall(text))
    return found
end

"""
`closure => names` for every closure of `fn` that can run in several threads
and assigns a variable `fn` itself assigns.
"""
function shared_in_threads(fn::Expr)
    outer = _scan(_body(fn); scoped = true)
    closures = Tuple{Any,Expr}[]                    # (name or nothing, expression), every depth
    function collect!(es)
        for e in es
            push!(closures, (_name(e), e))
            collect!(_scan(_body(e)).inner)
        end
    end
    collect!(outer.inner)
    named = Dict{Symbol,Vector{Expr}}()
    for (n, e) in closures
        n === nothing || push!(get!(named, n, Expr[]), e)
    end
    # Entries: an argument of a parallel call, an argument of a closure that
    # holds a threaded loop, and anything written inside such a loop.
    threaded_names = Set{Symbol}(n for (n, e) in closures if n !== nothing && _scan(_body(e)).threaded)
    entries = Expr[]
    function calls!(x)
        x isa Expr || return
        if x.head === :call && x.args[1] isa Symbol || (x.head === :call && x.args[1] isa Expr && x.args[1].head === :. )
            callee = x.args[1] isa Symbol ? x.args[1] : (x.args[1].args[end] isa QuoteNode ? x.args[1].args[end].value : nothing)
            if callee in PARALLEL_CALLS || callee in threaded_names
                for a in x.args[2:end]
                    a isa Symbol && haskey(named, a) && append!(entries, named[a])
                    _isclosure(a) && push!(entries, a)
                end
            end
        elseif x.head === :do && x.args[1] isa Expr && x.args[1].head === :call
            c = x.args[1].args[1]
            callee = c isa Symbol ? c : (c isa Expr && c.head === :. && c.args[end] isa QuoteNode ? c.args[end].value : nothing)
            (callee in PARALLEL_CALLS || callee in threaded_names) && push!(entries, x)
        end
        foreach(calls!, x.args)
    end
    calls!(_body(fn))
    # Reachable through the names a closure mentions.
    reached = Expr[]; queue = copy(entries)
    while !isempty(queue)
        e = popfirst!(queue)
        any(r -> r === e, reached) && continue
        push!(reached, e)
        for s in _symbols!(Set{Symbol}(), _body(e))
            haskey(named, s) && append!(queue, named[s])
        end
        append!(queue, _scan(_body(e)).inner)
    end
    found = Dict{String,Vector{Symbol}}()
    for e in reached
        s = _scan(_body(e))
        shared = sort!(collect(setdiff(intersect(s.assigned, outer.assigned), s.locals, _params(e))))
        isempty(shared) || (found[string(something(_name(e), "(anonymous) " * first(split(string(e), '\n'))[1:min(end, 60)]))] = shared)
    end
    return (; found, reached = length(reached), entries = length(entries))
end

end # module

@testset "closures the build runs in threads keep their variables to themselves" begin
    T = _ThreadedClosures
    # The forced unit is `module Compiler`'s, read as that module is (`compiler_source`).
    units = [("Builder/OwnershipUnit.jl", read(joinpath(T.SRC, "Builder", "OwnershipUnit.jl"), String), :generate),
             ("Builder/OverrideUnit.jl", read(joinpath(T.SRC, "Builder", "OverrideUnit.jl"), String), :generate),
             ("module Compiler", compiler_source(), :generate_inline_definitions)]
    @testset "$file: $fname" for (file, text, fname) in units
        fns = T.function_named(text, fname)
        @test length(fns) == 1
        isempty(fns) && continue
        r = T.shared_in_threads(only(fns))
        # The walk found the threaded closures at all: a rename of the helpers
        # that run them would otherwise leave this test passing on nothing.
        @test r.entries >= 2
        @test r.reached >= r.entries
        @test r.found == Dict{String,Vector{Symbol}}()
    end

    @testset "the walk sees the defect" begin
        src = """
        function generate(xs)
            judge(h, tag) = begin
                (ok, _) = probe(h)
                ok ? nothing : "bad"
            end
            mine(h, tag) = begin
                local ok
                (ok, _) = probe(h)
                ok ? nothing : "bad"
            end
            looped(h, tag) = begin
                for ok in h
                    ok && return nothing
                end
                "bad"
            end
            through(h, tag) = judge(h, tag)
            a = _each_verdict(judge, xs)
            b = _each_verdict(mine, xs)
            c = _each_verdict((h, i) -> through(h, i), xs)
            d = _each_verdict(looped, xs)
            e = _each_verdict(xs) do h, i
                msg = string(h)
                msg
            end
            f1 = 1; f2 = 2; f3 = 3; f4 = 4
            ok = false
            msg = ""
            return (a, b, c, d, e, ok, msg)
        end
        """
        fn = Meta.parse(src)
        r = T.shared_in_threads(fn)
        @test Set(keys(r.found)) == Set(["judge", first(k for k in keys(r.found) if startswith(k, "(anonymous)"))])
        @test r.found["judge"] == [:ok]
        @test only(v for (k, v) in r.found if startswith(k, "(anonymous)")) == [:msg]
        @test !haskey(r.found, "mine") && !haskey(r.found, "looped")
    end
end
