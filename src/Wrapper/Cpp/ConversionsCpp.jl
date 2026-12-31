# ConversionsCpp.jl — a smart pointer taken where one to a derived class is given
#
# Included by Wrapper.jl; it is `module Wrapper`. The build compiled, per smart pointer a
# parameter takes, the functions that make one from a smart pointer to a derived class
# (`Builder/OwnershipConversions.jl`, the metadata's `ownership.conversions`). Here:
#
#   * by value nothing at the call changes: `CxxObjects.byvalue` asks the kind, which the
#     wrapper tells what it is made from (`_conversions_chunk`);
#   * at a `const&` or a `&&` the body makes the one the call is given first
#     (`CxxObjects.converted`), and ends it after.

"The metadata's `ownership.conversions` of the convention this RepliBuild serves (`CxxObjects.CONVERSION_VERSION`)."
function _served_conversions(metadata)::Dict{String,Any}
    o = get(metadata, "ownership", nothing)
    t = o isa AbstractDict ? get(o, "conversions", nothing) : nothing
    t isa AbstractDict || return Dict{String,Any}()
    return Dict{String,Any}(String(k) => e for (k, e) in t
                            if e isa AbstractDict && get(e, "version", nothing) == CxxObjects.CONVERSION_VERSION)
end

"""
    _conversion_target(c_type, conversions) -> nothing | NamedTuple

The smart pointer a parameter refers to by `const&` or `&&` that C++ makes from another
one, a copy of which is enough: its `key` and its `kind` as the build described it.
`nothing` at every other position, one by value included (`CxxObjects.byvalue`).
"""
function _conversion_target(c_type::AbstractString, conversions::AbstractDict)
    isempty(conversions) && return nothing
    k = OwnershipUnit.conversion_key(c_type)
    (k === nothing || k[2] === :value) && return nothing
    e = get(conversions, k[1], nothing)
    (e isa AbstractDict && any(f -> f["copy"] == true, e["from"])) || return nothing
    kind = _kind_from_facts(k[1], e)
    (kind === nothing || kind.align > 16 || kind.size <= 0) && return nothing
    return (key = k[1], kind = kind)
end

"""
    _conversions_chunk(text, kinds, conversions) -> String

One `RepliBuild.CxxObjects.converts_from!(_RB_OWN_<id>, …)` line per smart pointer a kind
the text names is made from, in id order and then by type.
"""
function _conversions_chunk(text::AbstractString, kinds::AbstractDict, conversions::AbstractDict)
    isempty(conversions) && return ""
    io = IOBuffer()
    for id in sort!(unique(Int[parse(Int, m.captures[1]) for m in eachmatch(r"\b_RB_OWN_(\d+)\b", text)]))
        k = get(kinds, id, nothing)
        e = k === nothing ? nothing : get(conversions, k.key, nothing)
        (e isa AbstractDict && get(e, "end_symbol", nothing) == k.end_symbol) || continue
        for f in e["from"]
            println(io, "RepliBuild.CxxObjects.converts_from!(_RB_OWN_$id, $(repr(String(f["type"]))), ",
                    "$(repr(String(f["symbol"]))), $(f["copy"] == true), $(f["move"] == true))")
        end
    end
    body = String(take!(io))
    isempty(body) && return ""
    return "# The smart pointers C++ makes one of these from, to a class derived from the one it points at:\n" *
           "# the library makes it where a function takes the one and is given the other.\n" * body * "\n"
end
