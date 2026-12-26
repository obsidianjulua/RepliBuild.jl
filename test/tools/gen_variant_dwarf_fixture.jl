#!/usr/bin/env julia
# =============================================================================
# Regenerate test/fixtures/variant_owned.gcc10.readelf.txt
# =============================================================================
#
# THIS IS A DEVELOPER TOOL, NOT A TEST. It is wired into no suite.
#
# The debug information clang writes for test/variant_value_test/src/owned.cpp in
# C++17 against an OLD libstdc++, where the union inside a `std::variant` that is
# not plain data is plain itself (`_Uninitialized<T, false>` holds an aligned
# buffer) and only `_Variant_storage` around it is passed by its address. That is
# libstdc++ 14 and older; the copy committed was made with the headers of GCC
# 10.2, which a BinaryBuilder artifact has. Compile only, so nothing is linked:
#
#     julia --project=. test/tools/gen_variant_dwarf_fixture.jl <include/c++/10.2.0>
#
# The dump is trimmed to the DIEs `vo`'s functions reach through their types and
# to the attributes the parser reads, `DW_AT_decl_file` rewritten to 1 (a
# toolchain header) or 2 (the library). Before writing, the tool reads the trimmed
# dump through `parse_dwarf_dump` and refuses to write when a layout differs from
# the full dump's, when a machine path is left, or when the shape the fixture is
# for is not in it.

using RepliBuild
const C = RepliBuild.Compiler

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const OUT = joinpath(ROOT, "test", "fixtures", "variant_owned.gcc10.readelf.txt")
const KEPT = ("name", "byte_size", "type", "data_member_location", "calling_convention", "decl_file", "declaration",
              "external", "linkage_name", "encoding", "const_value", "low_pc", "high_pc", "upper_bound", "count", "alignment")
const PARTS = ("member", "inheritance", "template_type_param", "template_value_param", "subrange_type", "enumerator")

mutable struct Die
    depth::Int; offset::String; tag::String; attrs::Vector{Pair{String,String}}; kids::Vector{Die}; parent::Union{Die,Nothing}
end
attr(d, k) = (i = findfirst(p -> first(p) == k, d.attrs); i === nothing ? "" : last(d.attrs[i]))

function tree(text)
    all, stack = Die[], Die[]
    for l in split(text, '\n')
        m = match(r"^ <(\d+)><([0-9a-f]+)>: Abbrev Number: \d+(?: \(DW_TAG_(\w+)\))?", l)
        if m !== nothing
            m.captures[3] === nothing && (length(stack) > 0 && (resize!(stack, parse(Int, m.captures[1]))); continue)
            depth = parse(Int, m.captures[1])
            resize!(stack, min(length(stack), depth))
            d = Die(depth, m.captures[2], m.captures[3], [], [], isempty(stack) ? nothing : last(stack))
            d.parent === nothing || push!(d.parent.kids, d)
            push!(stack, d); push!(all, d)
        elseif !isempty(all)
            a = match(r"^    <[0-9a-f]+>\s+DW_AT_(\w+)\s*:\s?(.*)$", l)
            a === nothing || push!(last(all).attrs, String(a.captures[1]) => rstrip(String(a.captures[2])))
        end
    end
    return all
end

function main(headers)
    dir = mktempdir()
    src, obj = joinpath(ROOT, "test", "variant_value_test", "src", "owned.cpp"), joinpath(dir, "owned.o")
    extra = [joinpath(headers, d) for d in readdir(headers) if occursin("linux", d)]
    run(`clang++ -std=c++17 -g -fstandalone-debug -fPIC -nostdinc++ -isystem $headers $(reduce(vcat, (["-isystem", d] for d in extra); init = String[])) -I$(joinpath(ROOT, "test", "variant_value_test", "include")) -c $src -o $obj`)
    full = read(C.Tools.tool_cmd(`readelf --debug-dump=info $obj`), String)
    files = C._dwarf_file_tables(C._dwarf_dumper(), obj)
    all = tree(full)
    by = Dict(d.offset => d for d in all)
    keep = Set{Die}()
    function want(d)
        d in keep && return
        push!(keep, d)
        d.parent === nothing || want(d.parent)
        for k in d.kids
            k.tag in PARTS && want(k)
            d.tag == "subprogram" && k.tag == "formal_parameter" && want(k)
        end
        m = match(r"^<0x([0-9a-f]+)>", attr(d, "type"))
        m === nothing || want(by[m.captures[1]])
    end
    roots = [d for d in all if d.tag == "subprogram" && occursin(r"_ZN2vo\d+(?:make|take)_", attr(d, "linkage_name")) && !isempty(attr(d, "low_pc"))]
    foreach(want, roots)
    libfile(d) = occursin(r"owned\.(?:cpp|h)$", get(files[1], tryparse(Int, attr(d, "decl_file")), ""))
    io = IOBuffer()
    println(io, "Contents of the .debug_info section:\n\n  Compilation Unit @ offset 0:")
    function put(d)
        println(io, " <$(d.depth)><$(d.offset)>: Abbrev Number: 1 (DW_TAG_$(d.tag))")
        d.tag == "compile_unit" && println(io, "    <0>   DW_AT_producer    : (indexed string: 0): clang, libstdc++ of GCC $(basename(rstrip(headers, '/')))\n",
                                               "    <0>   DW_AT_language    : 33\t(C++14)")
        for (k, v) in d.attrs
            (k in KEPT && d.tag != "compile_unit") || continue
            k == "decl_file" && (v = libfile(d) ? "2" : "1")
            println(io, "    <$(d.offset)>   DW_AT_$(rpad(k, 18)): ", replace(v, r"^\((?:indexed|indirect) string[^)]*\): " => "(indexed string: 0): "))
        end
        kids = filter(in(keep), d.kids)
        foreach(put, kids)
        # The null DIE that closes the children, at an offset no DIE has.
        isempty(kids) || println(io, " <$(d.depth + 1)><f$(d.offset)>: Abbrev Number: 0")
    end
    put(first(all))
    text = String(take!(io))

    exported = Set(replace(attr(d, "linkage_name"), r"^\([^)]*\): " => "") for d in roots)
    layouts(t, f) = (sd = C.parse_dwarf_dump(t; file_tables = f, exported)[2];
                     Dict(k => [(m["name"], m["c_type"], m["offset"], m["size"]) for m in v["members"]]
                          for (k, v) in sd if haskey(v, "members") && (get(v, "toolchain", false) || occursin("Holds", k))))
    a, b = layouts(full, files), layouts(text, [Dict(1 => "/usr/include/c++/10/variant", 2 => "/work/owned.cpp")])
    a == b || error("the trimmed dump gives other layouts: $(symdiff(keys(a), keys(b)))")
    occursin(r"/home/|/usr/|\.julia", text) && error("a machine path is left in the dump")
    # What the fixture is for: a plain union under a storage that is not.
    pass(re) = only(unique(attr(d, "calling_convention")[1] for d in keep if occursin(re, attr(d, "name")) && !isempty(attr(d, "byte_size"))))
    pass(r"_Variadic_union<int, vo::Owner>") == '5' && pass(r"_Variant_storage<false, int, vo::Owner>") == '4' ||
        error("these headers do not have the shape the fixture is for")
    write(OUT, text)
    println("wrote $OUT ($(length(text)) bytes, $(length(keep)) of $(length(all)) DIEs)")
end

length(ARGS) == 1 || error("usage: gen_variant_dwarf_fixture.jl <the include/c++/<version> directory of a GCC 14 or older>")
main(abspath(ARGS[1]))
