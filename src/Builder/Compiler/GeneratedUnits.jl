# Compiler/GeneratedUnits.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# The units generated after the first link, for a single library and for a
# graph library: `GeneratedUnits`, the relink helpers, `run_generated_units!`
# (forced unit, ownership unit, thread-local accessors).

"""
    GeneratedUnits(config, sources, ir_files, linked_ir, binary_path, nounwind,
                   byval, thread_locals, compile, relink; provided = Dict())

A library after its first link, as steps 4b, 4d and 4c take it
(`run_generated_units!`): its sources and their IR, the module(s) it was
linked from, the library, and the facts read off that IR. The steps write
units of their own and ask the build that made the library for two things:
`compile(sources)`, every source's IR in order (a cache hit for each one
compiled before), and `relink(ir_files)`, `(linked_ir, library)`.
`compile_project` passes its own compile and link; graph mode
(`GraphMode.build_graph_project`) compiles a unit under the compile group it
chose for the library (`GraphBuild.unit_group`) and links as the graph's
first link did. `run_generated_units!` updates every field it relinks.

`provided` is what the libraries this one links already define (symbol =>
library file name): a row whose function one of them exports is theirs, and
the forced unit leaves it out (`_left_to_linked`). `linked_records` is their
`struct_definitions` and `record_abi`: the ownership unit plans with a record
this library's debug info only declares as they describe it
(`_with_linked_records`). Both empty for a single library.

`row_base` is where the forced unit's row ids start (`_rows_from`): the
functions it writes are named by row (`replibuild_default::d<id>`,
`replibuild_new::n<id>`), and a graph gives each C++ library a range of its
own (`GraphMode.row_base`), so no two libraries of one graph give one name to
two functions. 0 for a single library and the graph's first.
"""
mutable struct GeneratedUnits
    config::RepliBuildConfig
    sources::Vector{String}
    ir_files::Vector{String}
    linked_ir::Union{String,Vector{String}}
    binary_path::String
    nounwind::Set{String}
    byval::Dict{String,Vector{Dict{String,Any}}}
    thread_locals::Set{String}
    compile::Any
    relink::Any
    provided::Dict{String,String}
    linked_records::Dict{String,Any}
    row_base::Int
end

GeneratedUnits(config::RepliBuildConfig, sources, ir_files, linked_ir, binary_path, nounwind, byval,
               thread_locals, compile, relink; provided::AbstractDict = Dict{String,String}(),
               linked_records::AbstractDict = Dict{String,Any}(), row_base::Integer = 0) =
    GeneratedUnits(config, Vector{String}(sources), Vector{String}(ir_files), linked_ir, String(binary_path),
                   nounwind, byval, thread_locals, compile, relink, Dict{String,String}(provided),
                   Dict{String,Any}(linked_records), Int(row_base))

"""
How many row ids one library of a graph has (`GeneratedUnits`' `row_base`,
`GraphMode.row_base`): the default-argument and virtual-call rows, and apart
from them the heap rows. Bullet tries about 4,000 default-argument rows.
"""
const ROW_ID_STRIDE = 1_000_000

"""
    _rows_from(plan, base) -> plan

`plan` (a default-argument or heap plan: `candidates`, ids from 0) with every
candidate's id moved up by `base`; `plan` itself when `base` is 0. A plan
with more rows than `ROW_ID_STRIDE` would reach the next library's range and
is an error.
"""
function _rows_from(plan, base::Integer)
    (base == 0 || !(plan isa AbstractDict)) && return plan
    rows = get(plan, "candidates", Any[])
    out = Dict{String,Any}(plan)
    moved = Any[]
    for f in rows
        id = Int(f["id"])
        id < ROW_ID_STRIDE ||
            error("forced unit: row $id is past the $ROW_ID_STRIDE rows a library of a graph numbers " *
                  "(Compiler.ROW_ID_STRIDE); the next library's functions would take its names")
        push!(moved, merge(Dict{String,Any}(f), Dict{String,Any}("id" => id + Int(base))))
    end
    out["candidates"] = moved
    return out
end

"""
    _with_linked_records(structs, record_abi, linked) -> (structs, record_abi)

`structs` and `record_abi` with the records of `linked` (`struct_definitions`
and `record_abi` of the libraries this one links) whose names they lack: a
class this library's debug info only declares (constructor homing puts a
class's definition where its constructors are compiled, which is the library
that defines them) is described as the library that defines it describes
it, as the wrap does when it imports the type (Wrapper/TypeImports.jl). A
name `linked` marks `conflict` is several types there and is not taken. The
inputs themselves when `linked` is empty.
"""
function _with_linked_records(structs::AbstractDict, record_abi::AbstractDict, linked::AbstractDict)
    isempty(linked) && return (structs, record_abi)
    ls = get(linked, "struct_definitions", Dict{String,Any}())
    la = get(linked, "record_abi", Dict{String,Any}())
    s2 = Dict{String,Any}(structs)
    a2 = Dict{String,Any}(record_abi)
    conflicted(k) = (v = get(ls, k, nothing); v isa AbstractDict && get(v, "conflict", false) == true)
    for k in sort!(collect(String, keys(ls)))
        (haskey(s2, k) || conflicted(k)) && continue
        s2[k] = ls[k]
    end
    for k in sort!(collect(String, keys(la)))
        (haskey(a2, k) || haskey(structs, k) || conflicted(k)) && continue
        a2[k] = la[k]
    end
    return (s2, a2)
end

_ir_list(linked_ir) = linked_ir isa String ? [linked_ir] : linked_ir

"""
    _relink_with!(u, sources) -> Union{Nothing,Exception}

Compile `sources` (`u.compile`), run `between(ir_files)` (a check of the new
unit's IR, before its link), and relink (`u.relink`); on success `u` holds
the new sources, IR, linked module(s) and library and `nothing` is returned.
A failure returns the exception and leaves `u` as it was; an interrupt is
rethrown.
"""
function _relink_with!(u::GeneratedUnits, sources::Vector{String}; between = _ -> nothing)
    relinked = try
        ir = u.compile(sources)
        between(ir)
        (linked, lib) = u.relink(ir)
        (ir, linked, lib)
    catch e
        e isa InterruptException && rethrow()
        e
    end
    relinked isa Tuple || return relinked
    u.sources = sources
    (u.ir_files, u.linked_ir, u.binary_path) = relinked
    return nothing
end

"The library again from `u.sources` alone: what a step does when the library did not build with its unit."
function _relink_without!(u::GeneratedUnits)
    u.ir_files = u.compile(u.sources)
    (u.linked_ir, u.binary_path) = u.relink(u.ir_files)
    return u
end

"`nounwind` and `byval` read again off the module(s) `u` was last linked from."
function _refresh_link_facts!(u::GeneratedUnits)
    u.nounwind = _nounwind_definitions(_ir_list(u.linked_ir))
    u.byval = _byval_definitions(_ir_list(u.linked_ir))
    return u
end

"""
    _left_to_linked(plan, mplan, dplan, provided) -> (plan, mplan, dplan, left)

The forced unit's three plans without the rows a library this one links
already defines (`provided`: symbol => library): an inline constructor any of
whose variants it exports, or whose whole call it exports (`provided` then
names its `C4` key, `GraphMode.provided_symbols`), an inline member function
it exports, and a default-argument call of a member it exports (a
constructor: any variant, or its whole call).
Those are that library's to wrap, and its wrapper binds them; a graph wraps
a library after the ones it links and drops a function an earlier wrapper
binds (Wrapper/TypeImports.jl), so a second copy here would be compiled for
nothing. Each plan keeps what it left out under `linked` (`class`, `symbol`,
`library`); `left` counts them. Nothing changes when `provided` is empty.
"""
function _left_to_linked(plan::AbstractDict, mplan::AbstractDict, dplan::AbstractDict,
                         provided::AbstractDict{String,String})
    isempty(provided) && return (plan, mplan, dplan, 0)
    left = 0
    function by(f, ctor::Bool)
        sym = String(f["symbol"])
        names = ctor ? push!(_constructor_variants(sym), sym) : [sym]
        k = findfirst(n -> haskey(provided, n), names)
        return k === nothing ? nothing : provided[names[k]]
    end
    function split_rows(p, key, is_ctor)
        out = Dict{String,Any}(p)
        keep = Any[]
        linked = Any[x for x in get(p, "linked", Any[])]
        for f in get(p, key, Any[])
            lib = by(f, is_ctor(f))
            if lib === nothing
                push!(keep, f)
            else
                push!(linked, Dict{String,Any}("class" => f["class"], "symbol" => f["symbol"], "library" => lib))
                left += 1
            end
        end
        out[key] = keep
        isempty(linked) || (out["linked"] = linked)
        return out
    end
    plan = split_rows(plan, "forced", _ -> true)
    mplan = split_rows(mplan, "forced", _ -> false)
    # A default-argument row is one call of one member; several rows share it.
    dplan = split_rows(dplan, "candidates", f -> get(f, "ctor", false) == true)
    return (plan, mplan, dplan, left)
end

"`to` with the `linked` rows of `from` (`_left_to_linked`), which the unit's own plans do not carry."
function _with_linked(to::AbstractDict, from::AbstractDict)
    haskey(from, "linked") || return to
    out = Dict{String,Any}(to)
    out["linked"] = from["linked"]
    return out
end

"""
    run_generated_units!(u, metadata_path) -> String

Steps 4b, 4d and 4c of a build, after its first link and first extraction
(`metadata_path`): the forced unit (the inline constructors and member
functions the library declares and defines nowhere, and its calls with
default arguments left out), the ownership unit (what the compiler says
about each type returned or taken by value that C++ will not copy bytewise,
and the functions that end, copy and move one), and the thread-local
accessors, in that order. Each is planned from the latest extraction,
written and compiled beside the library's own units, the library relinked
with it and the metadata extracted again; a library that does not build
with a unit is built without it, every row refused with the linker's
reason. Returns the last metadata file; `u` holds the library it describes.

`compile_project` and graph mode both run it (`GeneratedUnits` says what
each passes).
"""
function run_generated_units!(u::GeneratedUnits, metadata_path::String)::String
    config = u.config
    # The plans step 4b settled, for any extraction after it.
    forced_plans = nothing

    # Step 4b: the inline constructors the library declares and no translation
    # unit of it defined (`inline_constructors` in the metadata, computed from
    # the first extraction: declared minus defined). A generated unit odr-uses
    # each through placement new (`generate_inline_constructors`); it is
    # compiled beside the others (every other IR is a cache hit), the library
    # is relinked with it and the metadata extracted again, now with those
    # constructors as definitions. The second extraction carries the plan with
    # each row's outcome instead of recomputing it.
    first_meta = _read_json(metadata_path)
    empty_plan() = Dict{String,Any}("forced" => Any[], "skipped" => Any[])
    plan = something(get(first_meta, "inline_constructors", nothing), empty_plan())
    # ...and the same for its other inline member functions (`inline_methods`):
    # the unit takes each one's address.
    mplan = something(get(first_meta, "inline_methods", nothing), empty_plan())
    # ...and the calls that leave default arguments out (`default_arguments`):
    # one function per call the header has defaults for.
    dplan = something(get(first_meta, "default_arguments", nothing), Dict{String,Any}("candidates" => Any[]))
    # ...and the functions that make an object with `new` (`heap_constructors`).
    hplan = something(get(first_meta, "heap_constructors", nothing), Dict{String,Any}("candidates" => Any[]))
    hplan isa AbstractDict || (hplan = Dict{String,Any}("candidates" => Any[]))
    hplan = Dict{String,Any}(hplan)
    # ...numbered in this library's range of a graph (`row_base`), so the
    # functions they become are named apart from another library's.
    dplan = _rows_from(dplan, u.row_base)
    hplan = _rows_from(hplan, u.row_base)
    # (A class with no constructor in its source is made by the library that
    # describes it first, as an override class is.)
    let described = get(u.linked_records, "struct_definitions", Dict{String,Any}())
        isempty(described) ||
            (hplan["candidates"] = Any[r for r in get(hplan, "candidates", Any[])
                                       if !(get(r, "implicit", false) == true && haskey(described, String(r["class"])))])
    end
    # ...less what a library this one links defines already (graph mode).
    left = 0
    if plan isa AbstractDict && mplan isa AbstractDict && dplan isa AbstractDict
        (plan, mplan, dplan, left) = _left_to_linked(plan, mplan, dplan, u.provided)
        _report_left_to_linked(plan, mplan, dplan)
    end
    # ...and the classes whose virtual functions Julia can implement: a
    # subclass of each, in a unit of its own linked with the forced unit
    # (`OverrideUnit`).
    vplan = _override_plan(u, first_meta)
    if config.wrap.language == :cpp && config.binary.type != :executable &&
       plan isa AbstractDict && mplan isa AbstractDict && dplan isa AbstractDict &&
       (left > 0 || !(isempty(get(plan, "forced", Any[])) && isempty(get(mplan, "forced", Any[])) &&
                      isempty(get(dplan, "candidates", Any[])) && isempty(get(hplan, "candidates", Any[])) &&
                      isempty(get(vplan, "candidates", Any[]))))
        planned = (plan, mplan, dplan)
        # What a row's definition may call: what the library's own IR
        # defines, hidden or not, and what the libraries it loads with
        # export (`_library_provides`).
        provides = _library_provides(u.linked_ir, u.binary_path)
        provides === nothing &&
            println("  forced unit: the libraries $(basename(u.binary_path)) loads with could not all be read: ",
                    "a row's undefined references are left to the link")
        (sources_b, plan, mplan, dplan) = generate_inline_definitions(config, u.sources, plan, mplan, dplan;
                                                                      provides = provides, heap = hplan,
                                                                      first_row = u.row_base,
                                                                      late_headers = _late_headers(get(first_meta, "struct_definitions", Dict{String,Any}())))
        (sources_v, vplan) = _override_unit().generate(config, sources_b, vplan; provides = provides,
                                                       late_headers = _late_headers(get(first_meta, "struct_definitions", Dict{String,Any}())))
        if length(sources_v) > length(u.sources)
            nforced = length(plan["forced"])
            nforced > 0 &&
                println("  ctors: $(nforced) inline constructor(s) of $(length(unique(String[f["class"] for f in plan["forced"]]))) class(es) " *
                        "declared in headers and defined nowhere: compiling their definitions")
            nmeth = length(mplan["forced"])
            nmeth > 0 &&
                println("  methods: $(nmeth) inline member function(s) of $(length(unique(String[f["class"] for f in mplan["forced"]]))) class(es) " *
                        "declared in headers and defined nowhere: compiling their definitions")
            defs = [f for f in dplan["bound"] if !haskey(f, "ends")]
            ndef = length(defs)
            nend = length(dplan["bound"]) - ndef
            nend > 0 &&
                println("  delete: $(nend) way(s) to end an object of a class with a virtual destructor: " *
                        "compiling the call through the object's vtable")
            ndef > 0 &&
                println("  defaults: $(ndef) call(s) of $(length(unique(String[f["symbol"] for f in defs]))) function(s) " *
                        "with default arguments left out: compiling their entry points")
            nheap = length(get(hplan, "bound", Any[]))
            nheap > 0 &&
                println("  new: $(nheap) way(s) to make an object of $(length(unique(String[h["class"] for h in hplan["bound"]]))) class(es) " *
                        "with C++ new; $(length(get(hplan, "plain", Any[]))) class(es) are plain data, made as Julia values")
            nover = length(vplan["classes"])
            nover > 0 &&
                println("  overrides: $(nover) class(es) whose virtual functions Julia can implement: compiling a subclass of each")
            # The forced unit is RepliBuild's own addition to the library. If
            # the library does not build with it, the library the project's
            # sources make still does: it is linked again without the unit, and
            # every row is reported with the reason. The first link above is
            # the project's own and stays a hard error.
            failed = _relink_with!(u, sources_v)
            if failed !== nothing && nover > 0
                # Without the subclasses first: the forced unit may be fine.
                (vplan, failed) = _without_overrides!(u, vplan, sources_b, failed)
            end
            isempty(vplan["classes"]) || _override_unit().brought!(vplan, u.sources, u.ir_files, u.config)
            if failed !== nothing
                why = _forced_unit_link_reason(failed)
                # An undefined symbol the load check names: the rows that
                # reach it are the ones the check before the relink
                # (`_unit_reach`) should have caught.
                culprits = _forced_rows_reaching(_ir_output_path(get_build_path(config), sources_b[end]),
                                                 plan, mplan, dplan, why; heap = hplan)
                isempty(culprits) || (why = why * " (reached from " * join(first(culprits, 8), ", ") *
                                            (length(culprits) > 8 ? ", …" : "") * ")")
                @warn "The library did not build with RepliBuild's forced unit (the inline constructors, " *
                      "member functions and default-argument calls it defines); it is built without it." reason = why
                (plan, mplan, dplan) = _forced_unit_refused(plan, mplan, dplan, why)
                hplan = Dict{String,Any}("candidates" => Any[], "bound" => Any[], "plain" => get(hplan, "plain", Any[]),
                                         "skipped" => Any[], "deleters" => Dict{String,Any}())
                rm(_forced_symbols_path(config); force = true)
                _relink_without!(u)
            end
            _refresh_link_facts!(u)
        end
        # What was left to a linked library stays named in the plans.
        (plan, mplan, dplan) = map(_with_linked, (plan, mplan, dplan), planned)
        dplan = Dict{String,Any}(dplan)
        dplan["destructors"] = _unbound_destructors(planned[3], dplan)
        delete!(dplan, "ends_why")
        # Extracted again even when no unit was written: the plans now carry
        # the rows the unit refused, which the wrap report names.
        metadata_path = save_compilation_metadata(config, u.sources, u.binary_path;
                                                  nounwind=u.nounwind, byval=u.byval,
                                                  linked_ir=_ir_list(u.linked_ir), unit_ir=u.ir_files,
                                                  thread_locals=u.thread_locals,
                                                  inline_constructors=plan, inline_methods=mplan,
                                                  default_arguments=dplan, heap_constructors=hplan,
                                                  overrides=vplan)
        forced_plans = (; inline_constructors = plan, inline_methods = mplan, default_arguments = dplan,
                          heap_constructors = hplan, overrides = vplan)
    end

    # Step 4d: what the compiler says about each type the library returns or
    # takes by value and will not copy bytewise (`FunctionGen.owned_key`): must
    # it be ended, can it be copied or moved. One line per type in a generated
    # unit (`OwnershipUnit`), which also defines the functions that end, copy
    # and move one. Planned from the extraction above, so the forced unit's
    # functions are among those asked about; the unit is compiled beside the
    # others (every other IR is a cache hit), the library relinked and the
    # metadata extracted again with the answers (`ownership`). A library that
    # does not build with the unit is built without it, every type refused
    # with the reason. Before step 4c, whose extraction carries these along.
    own_plan = nothing
    if config.wrap.language == :cpp && config.binary.type != :executable
        Own = _ownership_unit()
        meta_now = _read_json(metadata_path)
        # ...and, for a `std::string` a function takes as a parameter whose
        # constructor no image the wrapper can reach exports
        # (`_mark_string_constructors!`: libc++'s), a function on the type's
        # row that builds one from characters (`Own.string_keys`).
        # ...with the records the libraries it links describe and it only
        # declares (graph mode; `_with_linked_records`).
        (own_structs, own_abi) = _with_linked_records(get(meta_now, "struct_definitions", Dict{String,Any}()),
                                                      get(meta_now, "record_abi", Dict{String,Any}()),
                                                      u.linked_records)
        strings = Own.string_keys(get(meta_now, "functions", Any[]), own_abi)
        # ...and a smart pointer an object Julia implements is given to is held
        # even where the library takes it only by reference (`OverrideUnit`).
        pointers = _override_unit().smart_types(forced_plans === nothing ? nothing : forced_plans.overrides)
        oplan = Own.plan(get(meta_now, "functions", Any[]), own_structs, own_abi; pointers = pointers,
                         elsewhere = get(u.linked_records, "struct_definitions", Dict{String,Any}()), strings = strings,
                         template_headers = String[String(h) for h in config.types.template_headers])
        # ...and one line per class of this library that may be thrown, for
        # the function that sees a caught exception as it (ExceptionRows.jl).
        Own.add_exceptions!(oplan, keys(get(meta_now, "struct_definitions", Dict{String,Any}())), own_structs, own_abi;
                            thrown = Own.thrown_classes(_ir_list(u.linked_ir)),
                            template_headers = String[String(h) for h in config.types.template_headers])
        if !(isempty(oplan["candidates"]) && isempty(oplan["skipped"]))
            # What a row's functions may call (`_library_provides`, as for the
            # forced unit): a type whose row reaches anything else is refused
            # alone, before the relink. `nothing` (PE, or a closure that could
            # not be read) leaves it to the relink, which refuses the unit.
            own_provides = _library_provides(u.linked_ir, u.binary_path)
            (asked, sources_before) = (oplan, u.sources)
            (sources_o, oplan) = Own.generate_beside_members(config, sources_before, asked; provides = own_provides,
                                                             late_headers = _late_headers(own_structs))
            if length(sources_o) > length(u.sources)
                nexc = count(r -> Own.row_kind(r) === :exception, oplan["rows"])
                nown = count(r -> !any(k -> get(r, k, false) == true, ("fixed_only", "list_only", "list_elem", "container_only", "part_name", "stream", "member_only", "tuple", "conversion", "convert_only")), oplan["rows"]) - nexc
                (nown > 0 || nexc == 0) &&
                    println("  ownership: $nown type(s) " *
                            "returned or taken by value that C++ will not copy bytewise: asking the compiler about each")
                nexc > 0 && println("  ownership: $nexc class(es) that may be thrown: compiling a function that sees a ",
                                    "caught exception as each")
                nstr = count(r -> get(r, "string", false) == true && String(r["key"]) in strings, oplan["rows"])
                nstr > 0 && println("  ownership: $(nstr) std::string type(s) taken as parameters, whose constructor ",
                                    "no image exports or takes an allocator of its own: compiling a function that builds one")
                nfn = count(r -> get(r, "function", false) == true, oplan["rows"])
                nfn > 0 && println("  ownership: $(nfn) std::function type(s): compiling a function that makes one ",
                                   "from a Julia function, and one that calls it")
                nview = count(r -> Own.row_kind(r) === :view, oplan["rows"])
                nview > 0 && println("  ownership: $(nview) type(s) taken, returned or held that may be a view of characters: ",
                                     "asking the compiler, and compiling a function that builds one from a Julia string and one that reads one")
                narr = count(r -> Own.row_kind(r) === :array, oplan["rows"])
                narr > 0 && println("  ownership: $(narr) type(s) that may be an array (a std::vector): asking the compiler, ",
                                    "and compiling a function that builds one from elements and one that reads them")
                nfix = count(r -> Own.states_fixed(r), oplan["rows"])
                nfix > 0 && println("  ownership: $(nfix) type(s) that may be or hold a fixed array (a std::array): asking ",
                                    "the compiler how many elements of what")
                nlist = count(r -> Own.row_kind(r) === :list, oplan["rows"])
                nlist > 0 && println("  ownership: $(nlist) type(s) that may be a list of initial values (a ",
                                     "std::initializer_list): asking the compiler, and compiling a function that makes one")
                nelem = count(r -> get(r, "list_elem", false) == true, oplan["rows"])
                nelem > 0 && println("  ownership: $(nelem) class(es) such a list holds and nothing crosses by value: asking ",
                                     "the compiler how one is copied and ended")
                nstrm = count(r -> Own.row_kind(r) === :stream, oplan["rows"])
                nstrm > 0 && println("  ownership: $(nstrm) type(s) that may be a standard stream: asking the compiler, and ",
                                     "compiling the functions that make a string stream for a Julia IO")
                nctr = count(r -> Own.row_kind(r) === :container, oplan["rows"])
                nctr > 0 && println("  ownership: $(nctr) type(s) that may be a container (a map, a set, a list, an optional, a ",
                                    "library's own), $(count(r -> haskey(r, "part_name"), oplan["rows"])) type(s) inside one: asking the ",
                                    "compiler, and compiling functions that read, build and assign one")
                ntup = count(r -> Own.row_kind(r) === :tuple, oplan["rows"])
                ntup > 0 && println("  ownership: $(ntup) type(s) that may be a pair or a tuple of plain data: asking the compiler ",
                                    "what each element is and where")
                nconv = count(r -> Own.row_kind(r) === :conversion, oplan["rows"])
                nconv > 0 && println("  ownership: $(nconv) pair(s) of smart pointers to a class and one derived from it: compiling a ",
                                     "function that makes the one a function takes from the other")
                nmem = count(r -> get(r, "member", false) == true, oplan["rows"])
                nmem > 0 && println("  ownership: $(nmem) type(s) the members of the library's records have (containers, strings, ",
                                    "smart pointers, atomics), $(count(r -> get(r, "member_only", false) == true, oplan["rows"])) of them no ",
                                    "function names: compiling functions that read and write one")
                for s in get(oplan, "same", Any[])
                    println("  ownership: `$(s["key"])` is `$(s["as"])` spelled another way (the compiler says they ",
                            "are one type): one row for both")
                end
                relink_own() = _relink_with!(u, sources_o; between = _ ->
                    Own.checked!(oplan, _ir_output_path(get_build_path(config), _own_unit_path(config))))
                failed = relink_own()
                if failed !== nothing && any(r -> get(r, "member", false) == true, oplan["rows"])
                    # Once more with what the calls ask alone: a member costs none its row.
                    (sources_o, oplan) = Own.generate(config, sources_before, Own.without_members(asked, _forced_unit_link_reason(failed));
                                                      provides = own_provides, late_headers = _late_headers(own_structs))
                    failed = relink_own()
                end
                if failed === nothing
                    Own.exported!(oplan, _runtime_defined_names(u.binary_path))
                else
                    why = _forced_unit_link_reason(failed)
                    @warn "The library did not build with RepliBuild's ownership unit; it is built " *
                          "without it, and no object it returns by value is ended." reason = why
                    Own.refused!(oplan, why)
                    rm(_own_unit_path(config); force = true)
                    _relink_without!(u)
                end
                _refresh_link_facts!(u)
            end
            own_plan = oplan
            metadata_path = save_compilation_metadata(config, u.sources, u.binary_path;
                                                      nounwind=u.nounwind, byval=u.byval,
                                                      linked_ir=_ir_list(u.linked_ir), unit_ir=u.ir_files,
                                                      thread_locals=u.thread_locals, ownership=own_plan,
                                                      (forced_plans === nothing ? (;) : forced_plans)...)
        end
    end

    # Step 4c: one accessor per thread-local global (`_tls_accessor_plan`),
    # compiled into the library: a thread-local variable's address depends on
    # the thread that asks, and the compiler computes it. The unit is compiled
    # beside the others (every other IR is a cache hit), the library relinked
    # and the metadata extracted again with each row's outcome; with no unit
    # to compile, nothing is done again. A library that does not build with
    # the unit is built without it, every row refused.
    if config.binary.type != :executable && !isempty(u.thread_locals)
        tls_rows = _tls_accessor_plan(get(_read_json(metadata_path), "globals", Dict{String,Any}()),
                                      config.wrap.language; exported = _runtime_defined_names(u.binary_path))
        (sources_t, tls_rows) = generate_tls_accessors(config, u.sources, tls_rows)
        # No unit (every row refused): the metadata has each reason already.
        if length(sources_t) > length(u.sources)
            n = count(r -> haskey(r, "accessor"), tls_rows)
            println("  tls: $n thread-local global(s): compiling an accessor for each")
            failed = _relink_with!(u, sources_t; between = _ ->
                _tls_rows_checked(tls_rows, _ir_output_path(get_build_path(config), _tls_unit_path(config))))
            if failed !== nothing
                why = _forced_unit_link_reason(failed)
                @warn "The library did not build with RepliBuild's thread-local accessors; it is " *
                      "built without them, and their globals get no accessor." reason = why
                _tls_unit_refused(tls_rows, why)
                rm(_tls_unit_path(config); force = true)
                _relink_without!(u)
            end
            _refresh_link_facts!(u)
            # With what steps 4b and 4d settled, when they ran.
            settled = merge(forced_plans === nothing ? (;) : forced_plans,
                            own_plan === nothing ? (;) : (; ownership = own_plan))
            metadata_path = save_compilation_metadata(config, u.sources, u.binary_path;
                                                      nounwind=u.nounwind, byval=u.byval,
                                                      linked_ir=_ir_list(u.linked_ir), unit_ir=u.ir_files,
                                                      thread_locals=u.thread_locals, tls_accessors=tls_rows,
                                                      settled...)
        end
    end
    return metadata_path
end

"The build's line for the rows a linked library defines (`_left_to_linked`), by library."
function _report_left_to_linked(plan::AbstractDict, mplan::AbstractDict, dplan::AbstractDict)
    by_lib = Dict{String,Vector{Int}}()
    for (k, p) in enumerate((plan, mplan, dplan)), r in get(p, "linked", Any[])
        get!(() -> [0, 0, 0], by_lib, String(r["library"]))[k] += 1
    end
    for lib in sort!(collect(keys(by_lib)))
        (c, m, d) = by_lib[lib]
        println("  forced unit: left to $lib, which this library links and which defines them: ",
                join(String[s for s in (c > 0 ? "$c inline constructor(s)" : "",
                                        m > 0 ? "$m inline member function(s)" : "",
                                        d > 0 ? "$d default-argument call(s)" : "") if !isempty(s)], ", "))
    end
    return nothing
end

"""
The generated unit that asks the compiler about the types this library returns
or takes by value and will not copy bytewise, and defines the functions that
end, copy and move one (`OwnershipUnit`, step 4d), if this build writes one.
"""
_own_unit_path(config::RepliBuildConfig) = joinpath(get_cache_path(config), "replibuild_own.cpp")

# `OwnershipUnit` is loaded after IRGen (which types need its facts is
# `FunctionGen.owned_key`'s answer), so it is looked up when a build runs.
_ownership_unit() = getfield(parentmodule(@__MODULE__), :OwnershipUnit)
# `OverrideUnit`, loaded after `OwnershipUnit`, whose preamble its unit includes.
_override_unit() = getfield(parentmodule(@__MODULE__), :OverrideUnit)

# The classes a unit derives from (`OverrideUnit.plan`), planned from the first
# extraction; none for C, or for an executable.
function _override_plan(u::GeneratedUnits, meta::AbstractDict)
    config = u.config
    (config.wrap.language == :cpp && config.binary.type != :executable) ||
        return Dict{String,Any}("candidates" => Any[], "skipped" => Any[])
    return _override_unit().plan(get(meta, "struct_definitions", Dict{String,Any}()),
                                 get(meta, "record_abi", Dict{String,Any}());
                                 functions = get(meta, "functions", Any[]),
                                 exclude = config.wrap.exclude_symbols, template_headers = config.types.template_headers,
                                 linked = get(u.linked_records, "struct_definitions", Dict{String,Any}()),
                                 first_id = u.row_base)
end

# The library did not link with the subclasses' unit in it: they are refused,
# and it is linked with the forced unit alone, where there is one. Answers the
# plan and what that second link failed with, or `nothing`.
function _without_overrides!(u::GeneratedUnits, vplan::AbstractDict, sources::Vector{String}, failed)
    why = _forced_unit_link_reason(failed)
    @warn "The library did not build with RepliBuild's subclasses for virtual functions implemented in Julia; " *
          "it is built without them." reason = why
    rm(_override_unit().unit_path(u.config); force = true)
    vplan = _override_unit().refused(vplan, why)
    length(sources) > length(u.sources) && return (vplan, _relink_with!(u, sources))
    _relink_without!(u)
    return (vplan, nothing)
end

# The thunk generator, loaded after the Builder: the build asks it which
# virtual calls it cannot make through the vtable (`_virtual_dispatch_plan`).
_jlcs_ir_generator() = getfield(parentmodule(@__MODULE__), :JLCSIRGenerator)
