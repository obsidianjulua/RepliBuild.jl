#!/usr/bin/env julia
# =============================================================================
# Regenerate test/fixtures/declared_string.*.readelf.txt
# =============================================================================
#
# THIS IS A DEVELOPER TOOL, NOT A TEST. It is wired into no suite. It needs
# clang++, libstdc++ and GNU readelf (Linux), and writes three trimmed dumps
# that `test_std_strings.jl` reads:
#
#     julia --project=. test/tools/gen_declared_string_fixture.jl
#
#   declared_string.library.readelf.txt  a small library (a `const
#       std::string&` parameter, a `std::string` return, a record holding one)
#       built with `-Xclang -fno-use-ctor-homing`: its DWARF only DECLARES
#       `std::__cxx11::basic_string<char>`, because libstdc++ declares the
#       instantiation `extern` and clang then describes the class where it is
#       instantiated, in libstdc++.
#   declared_string.probe.readelf.txt  the unit `Compiler._string_probe`
#       compiles for that type (`_string_probe_text`), with the same flags and
#       `-g -fstandalone-debug`: the definition.
#   declared_string.homing.readelf.txt  the same library under plain `-g`
#       (constructor homing, clang's default), which defines the class here:
#       the answer the other two must give together.
#
# Each dump is trimmed to the DIEs the test reads: the library's functions and
# record (or the probe's function), everything their attributes reference, the
# namespaces around them, and of a record its members, bases, template
# parameters and the constructors and destructor it declares. Readelf's own
# lines are kept as they are. The script refuses to write a fixture that does
# not show the shape it is for.

using RepliBuild

const OUT = joinpath(@__DIR__, "..", "fixtures")
const FLAGS = ["-std=c++11", "-O2", "-fPIC", "-g"]
const NO_HOMING = ["-Xclang", "-fno-use-ctor-homing"]

const HEADER = """
#include <string>
namespace tx {
struct Named { int id; std::string name; };
unsigned long length_of(const std::string& s);
std::string greet(const std::string& who);
Named make_named(int id, const char* name);
}
"""
const SOURCE = """
namespace tx {
unsigned long length_of(const std::string& s) { return s.size(); }
std::string greet(const std::string& who) { return "hello " + who; }
Named make_named(int id, const char* name) { return Named{id, name}; }
}
"""
const STRING = "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >"

function build(dir, name, text, flags)
    src = joinpath(dir, name * ".cpp")
    write(src, text)
    lib = joinpath(dir, "lib" * name * ".so")
    # Compiled where it is, its directory spelled `/src/ds`: no machine path in the fixture.
    run(Cmd(`clang++ $flags -fdebug-prefix-map=$dir=/src/ds -shared -o $lib $(basename(src))`; dir))
    return read(`readelf --debug-dump=info $lib`, String)
end

struct Die
    depth::Int
    offset::String
    tag::String
    lines::Vector{String}
    parent::Int          # index in the list, 0 for none
end

# The dump as DIEs (a terminator is a Die of tag "") and the lines before each unit.
function dies_of(dump)
    dies = Die[]
    pre = Dict{Int,Vector{String}}()            # index of a unit's first DIE => lines before it
    pending = String[]
    stack = Int[]                                # open DIEs by depth
    for line in split(dump, '\n')
        m = match(r"^\s*<(\d+)><([0-9a-f]+)>: Abbrev Number: (\d+)(?: \((DW_TAG_\w+)\))?", line)
        if m === nothing
            # An attribute belongs to the DIE above it; anything else (a
            # unit's header, a blank line) comes before the next DIE.
            if !isempty(dies) && occursin(r"^\s+<[0-9a-f]+>\s+DW_AT_", line)
                push!(dies[end].lines, line)
            else
                push!(pending, line)
            end
            continue
        end
        d = parse(Int, m.captures[1])
        while length(stack) > d
            pop!(stack)
        end
        parent = d == 0 ? 0 : stack[d]
        tag = m.captures[3] == "0" ? "" : String(something(m.captures[4], ""))
        push!(dies, Die(d, m.captures[2], tag, [String(line)], parent))
        if !isempty(pending)
            pre[length(dies)] = copy(pending)
            empty!(pending)
        end
        tag == "" || (length(stack) == d ? push!(stack, length(dies)) : (stack[d + 1] = length(dies)))
    end
    return dies, pre
end

attr(die, name) = (for l in die.lines
                       m = match(Regex("DW_AT_$name\\s*:\\s*(?:\\(indexed string: 0x[0-9a-f]+\\): )?(.*)\$"), l)
                       m === nothing || return strip(m.captures[1])
                   end; nothing)

function trim(dump, is_root)
    dies, pre = dies_of(dump)
    by_offset = Dict(d.offset => i for (i, d) in enumerate(dies) if d.tag != "")
    keep = falses(length(dies))
    work = Int[]
    want(i) = (i == 0 || keep[i]) || (keep[i] = true; push!(work, i))
    bare(n) = replace(String(something(n, "")), r"<.*$" => "")
    for (i, d) in enumerate(dies)
        d.tag != "" && is_root(d) && want(i)
    end
    while !isempty(work)
        i = pop!(work)
        d = dies[i]
        want(d.parent)
        for l in d.lines, m in eachmatch(r"<0x([0-9a-f]+)>", l)
            occursin("DW_AT_sibling", l) && continue
            haskey(by_offset, m.captures[1]) && want(by_offset[m.captures[1]])
        end
        # A DIE's own children, as the parser reads them.
        d.tag in ("DW_TAG_compile_unit", "DW_TAG_namespace") && continue
        record = d.tag in ("DW_TAG_structure_type", "DW_TAG_class_type", "DW_TAG_union_type")
        own = bare(attr(d, "name"))
        for (j, c) in enumerate(dies)
            (c.parent == i && c.tag != "") || continue
            if record
                c.tag in ("DW_TAG_member", "DW_TAG_inheritance", "DW_TAG_template_type_param",
                          "DW_TAG_template_value_param") && (want(j); continue)
                c.tag == "DW_TAG_subprogram" && !isempty(own) &&
                    attr(c, "name") in (own, "~" * own) && want(j)
            elseif d.tag == "DW_TAG_subprogram"
                c.tag in ("DW_TAG_formal_parameter", "DW_TAG_unspecified_parameters",
                          "DW_TAG_template_type_param", "DW_TAG_template_value_param") && want(j)
            else
                want(j)
            end
        end
    end
    io = IOBuffer()
    has_kept_child = falses(length(dies))
    for (i, d) in enumerate(dies)
        keep[i] && d.parent > 0 && (has_kept_child[d.parent] = true)
    end
    for (i, d) in enumerate(dies)
        haskey(pre, i) && keep[i] && foreach(l -> println(io, l), pre[i])
        if d.tag == ""
            (d.parent > 0 && keep[d.parent] && has_kept_child[d.parent]) && println(io, d.lines[1])
        elseif keep[i]
            foreach(l -> println(io, l), d.lines)
        end
    end
    return String(take!(io)), count(keep)
end

function main()
    mktempdir() do dir
        write(joinpath(dir, "txt.h"), HEADER)
        text = "#include \"txt.h\"\n" * SOURCE
        library = build(dir, "library", text, vcat(FLAGS, NO_HOMING))
        homing = build(dir, "homing", text, FLAGS)
        probe = build(dir, "probe", RepliBuild.Compiler._string_probe_text([STRING]),
                      vcat(FLAGS, NO_HOMING, ["-fstandalone-debug"]))
        lib_root(d) = (d.tag == "DW_TAG_subprogram" && occursin(r"_ZN2tx", something(attr(d, "linkage_name"), ""))) ||
                      (d.tag == "DW_TAG_structure_type" && attr(d, "name") == "Named")
        probe_root(d) = d.tag == "DW_TAG_subprogram" && attr(d, "name") == "replibuild_string_probe_0"
        out = Dict("library" => trim(library, lib_root), "homing" => trim(homing, lib_root),
                   "probe" => trim(probe, probe_root))
        # Not vacuous: each dump shows the shape it stands for, and the
        # parser reads it so.
        P = RepliBuild.Compiler.parse_dwarf_dump
        key = "basic_string<char, std::char_traits<char>, std::allocator<char> >"
        for (name, (t, n)) in out
            println(name, ": ", n, " DIEs, ", count(==('\n'), t), " lines")
        end
        lib_abi = P(out["library"][1])[5]
        get(get(lib_abi, key, Dict()), "declaration_only", false) == true ||
            error("the library dump does not only declare the string: is constructor homing off?")
        occursin("_M_string_length", out["library"][1]) && error("the library dump defines the string")
        for name in ("probe", "homing")
            lay = get(get(P(out[name][1])[5], key, Dict()), "string_layout", Dict())
            isempty(get(lay, "leaves", [])) && error("the $name dump does not lay the string out")
            get(lay, "constructor", nothing) === nothing && error("the $name dump declares no constructor")
            get(lay, "destructor", nothing) === nothing && error("the $name dump declares no destructor")
        end
        for (name, (t, _)) in out
            write(joinpath(OUT, "declared_string.$name.readelf.txt"), t)
        end
    end
end

main()
