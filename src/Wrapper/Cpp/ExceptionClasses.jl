# ExceptionClasses.jl - the exception classes of a C++ wrapper: the line per
# struct that lets `RepliBuild.exception_object(e, T)` see a thrown object as
# it (`CxxExceptions.class_row`), from the metadata's `ownership.exceptions`
# (`Builder/ExceptionRows.jl`).

"""
    _exception_class_chunk(metadata, emitted, sanitize) -> String

One `RepliBuild.CxxExceptions.class_row` line per class the build has a
function for (`ownership.exceptions`) or tried and could not serve
(`ownership.not_exceptions`), sorted, for the structs in `emitted`: those the
final text defines as this module's own (an imported type's line is its
owner's). Written after every type. Empty for metadata without either.
"""
function _exception_class_chunk(metadata::AbstractDict, emitted, sanitize)
    own = get(metadata, "ownership", nothing)
    own isa AbstractDict || return ""
    lines = Dict{String,String}()
    refused = String[]
    for (section, served) in (("exceptions", true), ("not_exceptions", false))
        rows = get(own, section, nothing)
        rows isa AbstractDict || continue
        for key in sort!(collect(String, keys(rows)))
            jn = String(sanitize(key))
            (jn in emitted && !haskey(lines, jn)) || continue
            r = rows[key]
            name = repr(String(r["name"]))
            lines[jn] = "RepliBuild.CxxExceptions.class_row(::Core.Type{$jn}) = " *
                (served ? "RepliBuild.CxxExceptions.ClassRow($name, $(repr(String(r["symbol"]))), LIBRARY_PATH)" :
                          "RepliBuild.CxxExceptions.NoClassRow($name, $(repr(String(r["reason"]))))")
            served || push!(refused, "$(r["name"]) ($(r["reason"]))")
        end
    end
    isempty(lines) && return ""
    n = length(lines) - length(refused)
    n > 0 && println("  wrap: $n exception class(es): `RepliBuild.exception_object(e, T)` is the thrown object as one of them")
    isempty(refused) ||
        println("  wrap: $(length(refused)) exception class(es) a thrown object cannot be seen as: ",
                join(first(refused, 8), "; "), length(refused) > 8 ? "; …" : "")
    return "# The exception classes of this library: how the C++ object an exception threw is seen as each\n" *
           "# (`RepliBuild.exception_object(e, T)`), by the function the build compiled for it.\n" *
           join((lines[k] for k in sort!(collect(keys(lines)))), "\n") * "\n\n"
end
