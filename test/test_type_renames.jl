#!/usr/bin/env julia
# test/test_type_renames.jl — `[wrap.rename_types]`: a Julia name for a type
# (2026-12-31).
#
# The table is resolved once per wrap against the metadata's types
# (`_resolve_type_renames`, Wrapper/Utils/TypeRenames.jl) and both type
# sanitizers answer from it, so every emitter follows; a class's member
# functions take the name through `_julia_function_name`. This file holds the
# key, how an entry finds its type, each mistake that is an error, what follows
# the name, and that the older names are bound nowhere.
# test_type_renames_live.jl builds a library and calls it.
#
# No toolchain: synthetic metadata, and the metadata the precompile workload uses.
#
# Negative check: make `_planned_name` call `_own_planned_name` always, and
# every testset but "the key" and "mistakes" fails.

using Test
using RepliBuild
using Libdl
using Logging: with_logger, NullLogger
import TOML
import JSON

const _TR_W = RepliBuild.Wrapper
const _TR_CM = RepliBuild.ConfigurationManager

function _tr_config(dir, language, renames; functions = Dict{String,Any}(), extra = Dict{String,Any}())
    toml = joinpath(dir, "replibuild.toml")
    wrap = Dict{String,Any}("language" => language, "use_clang_jl" => false)
    isempty(renames) || (wrap["rename_types"] = renames)
    isempty(functions) || (wrap["rename"] = functions)
    open(toml, "w") do io
        TOML.print(io, merge(Dict{String,Any}("project" => Dict("name" => "renamer", "root" => dir), "wrap" => wrap,
                                              "cache" => Dict("enabled" => false)), extra))
    end
    return _TR_CM.load_config(toml)
end

# The wrapper's text for a library that is a stand-in file, and its type manifest.
function _tr_wrap(metadata, language, renames; functions = Dict{String,Any}())
    mktempdir() do dir
        cfg = _tr_config(dir, language, renames; functions)
        out = _TR_CM.get_output_path(cfg)
        mkpath(out)
        lib = joinpath(out, "librenamer." * Libdl.dlext)
        write(lib, "stand-in library")
        open(io -> JSON.print(io, metadata), joinpath(out, "compilation_metadata.json"), "w")
        file = open(io -> redirect_stdout(() -> with_logger(() -> _TR_W.wrap_library(cfg, lib), NullLogger()), io),
                    joinpath(dir, "said"), "w")
        text = replace(read(file, String), dir => "DIR", r"^# Generated: .*$"m => "", r"(?<=@__DIR__, )\"\w{16}\"" => "KEY")
        return (text, RepliBuild._read_json(joinpath(out, "type_manifest.json"))["types"])
    end
end
_tr_error(f) = try f(); "" catch e; sprint(showerror, e) end
_tr_defines(text, name) = haskey(_TR_W._toplevel_names(text), name)
_tr_token(text, name) = occursin(Regex("(?<![A-Za-z0-9_])\\Q$name\\E(?![A-Za-z0-9_])"), text)

_tr_type(jt, ct) = Dict{String,Any}("julia_type" => jt, "c_type" => ct)
_tr_member(name, jt, ct, off, size) =
    merge(_tr_type(jt, ct), Dict{String,Any}("name" => name, "offset" => "0x" * string(off; base = 16), "size" => size))
_tr_record(size, scope, members...) = Dict{String,Any}(
    "kind" => "struct", "byte_size" => "0x" * string(size; base = 16), "scope" => scope, "scopes" => Any[scope],
    "members" => Any[members...])
_tr_enum(scope, pairs...) = Dict{String,Any}(
    "kind" => "enum", "julia_type" => "Cuint", "underlying_type" => "unsigned int", "byte_size" => "0x4", "scope" => scope,
    "scopes" => Any[scope], "enumerators" => Any[Dict{String,Any}("name" => n, "value" => v) for (n, v) in pairs])
_tr_fn(name, mangled, ret, params...; class = "", demangled = name) = Dict{String,Any}(
    "name" => name, "mangled" => mangled, "demangled" => demangled, "class" => class, "is_method" => !isempty(class),
    "is_vararg" => false, "nounwind" => true, "is_noexcept" => true, "parameters_source" => "dwarf", "return_type_source" => "dwarf",
    "parameters" => Any[merge(_tr_type(p[2], p[3]), Dict{String,Any}("name" => p[1])) for p in params], "return_type" => _tr_type(ret...))

_tr_c() = Dict{String,Any}(
    "functions" => Any[
        _tr_fn("loop_make", "loop_make", ("loop_s", "struct loop_s"), ("n", "Cint", "int")),
        _tr_fn("loop_run", "loop_run", ("Cint", "int"), ("l", "Ptr{loop_s}", "struct loop_s*"), ("k", "kind", "enum kind")),
        _tr_fn("flag_of", "flag_of", ("Cint", "int"), ("f", "Ptr{Int16}", "struct Int16*"), ("n", "Int16", "short")),
        _tr_fn("open_it", "open_it", ("Ptr{handle}", "struct handle*"), ("h", "Ptr{handle}", "struct handle*")),
    ],
    "struct_definitions" => Dict{String,Any}(
        "loop_s" => _tr_record(16, "", _tr_member("n", "Cint", "int", 0, 4), _tr_member("d", "Cdouble", "double", 8, 8)),
        "holder" => _tr_record(24, "", _tr_member("l", "loop_s", "struct loop_s", 0, 16), _tr_member("k", "kind", "enum kind", 16, 4)),
        "Int16" => _tr_record(8, "", _tr_member("a", "Cint", "int", 0, 4), _tr_member("b", "Cint", "int", 4, 4)),
        "__enum__kind" => _tr_enum("", "ONE" => 1, "TWO" => 2),
        "__enum__kind2" => _tr_enum("", "ONE" => 5, "THREE" => 9)),
    "type_typedefs" => Dict{String,Any}("loop_t" => Any["loop_s"], "holder" => Any["holder"]),
    "globals" => Dict{String,Any}(), "record_abi" => Dict{String,Any}())

@testset "[wrap.rename_types]" begin

    @testset "the key" begin
        mktempdir() do dir
            cfg = _tr_config(dir, "c", Dict("loop_s" => "Loop"))
            @test cfg.wrap.rename_types == Dict("loop_s" => "Loop")
            _TR_CM.save_config(cfg)
            @test _TR_CM.load_config(cfg.config_file).wrap.rename_types == Dict("loop_s" => "Loop")
            h = RepliBuild.PackageRegistry.hash_config(cfg)
            @test h != RepliBuild.PackageRegistry.hash_config(_tr_config(dir, "c", Dict("loop_s" => "Loop2")))
            kept = RepliBuild.Discovery._collect_preserved_sections(cfg.config_file)
            @test kept[("wrap", "rename_types")] == Dict("loop_s" => "Loop2")
            for bad in ("no name", "Loop!", "end", "3x", "", "A.B")
                @test occursin("\"loop_s\" = $(repr(bad))", _tr_error(() -> _tr_config(dir, "c", Dict("loop_s" => bad))))
            end
            @test occursin("must be a plain", _tr_error(() -> _tr_config(dir, "c", Dict("loop_s" => 3))))
            @test occursin("empty key", _tr_error(() -> _tr_config(dir, "c", Dict(" " => "A"))))
            for (section, table) in ("graph" => Dict("source" => "."), "rust" => Dict("manifest" => "Cargo.toml"))
                err = _tr_error(() -> _tr_config(dir, section == "rust" ? "rust" : "cpp", Dict("a" => "A"); extra = Dict{String,Any}(section => table)))
                @test occursin("[wrap.rename_types] does not work in a [$section] project", err)
            end
        end
    end

    @testset "a C library's struct, enum, handle and struct named like a Julia type" begin
        (before, _) = _tr_wrap(_tr_c(), "c", Dict{String,Any}())
        (text, manifest) = _tr_wrap(_tr_c(), "c", Dict("loop_s" => "Loop", "kind" => "Kind", "handle" => "Handle", "Int16" => "Flag"))
        for (old, new) in ("loop_s" => "Loop", "kind" => "Kind", "handle" => "Handle", "c_Int16" => "Flag")
            @test (old, _tr_defines(before, old), _tr_defines(before, new)) == (old, true, false)
            @test (new, _tr_defines(text, old), _tr_defines(text, new)) == (new, false, true)
        end
        # Two enums share `ONE`: each is bound behind its enum's name, which is the new one here.
        @test _tr_defines(before, "kind_ONE") && _tr_defines(text, "Kind_ONE") && !_tr_defines(text, "kind_ONE")
        @test _tr_defines(text, "kind2_ONE")
        # C's `short` is no struct of the library.
        @test occursin(r"ccall\(\(:flag_of, LIBRARY_PATH\), Cint, \(Ptr\{Flag\}, Int16,?\)", text)
        @test occursin("loop_t = Loop\n", text)
        @test occursin(":Loop => 16", text) && !occursin(":loop_s => 16", text)
        @test manifest["loop_s"]["julia_name"] == "Loop" && manifest["Int16"]["julia_name"] == "Flag"

        # A typedef name may be the chosen one, and then is the type itself.
        (text, _) = _tr_wrap(_tr_c(), "c", Dict("loop_s" => "loop_t"))
        @test occursin(r"^struct loop_t$"m, text) && !occursin("const loop_t", text) && !_tr_defines(text, "loop_s")
    end

    @testset "C++: by any of its names, and what follows" begin
        md() = RepliBuild._read_json(joinpath(pkgdir(RepliBuild), "src", "precompile", "stress.metadata.json"))
        key = first(k for k in sort!(collect(keys(md()["struct_definitions"]))) if !startswith(k, "__enum__") &&
                    _TR_W._plain_identifier(k) && any(f -> get(f, "class", "") == k, md()["functions"]))
        fns = [f for f in md()["functions"] if get(f, "class", "") == key]
        (before, _) = _tr_wrap(md(), "cpp", Dict{String,Any}())
        (text, _) = _tr_wrap(md(), "cpp", Dict(key => "Renamed"))
        prefixed(t, p) = sort!([n[length(p)+2:end] for n in _TR_W._defined_names(t) if startswith(n, p * "_") && !occursin("_as_", n)])
        @test !isempty(fns) && !isempty(prefixed(before, key))
        @test !_tr_defines(text, key) && _tr_defines(text, "Renamed") && isempty(prefixed(text, key))
        @test sort(replace.(prefixed(before, key), Regex("\\b(destroy_|delete_)?$key\\b") => s -> replace(s, key => "Renamed"))) ==
              prefixed(text, "Renamed")
        # [wrap.rename] still wins, keyed by the name before or after, and by symbol.
        f = first(f for f in fns if !endswith(f["name"], key) && _tr_defines(before, "$(key)_$(f["name"])"))
        for k in ("$(key)_$(f["name"])", "Renamed_$(f["name"])", f["mangled"])
            (t, _) = _tr_wrap(md(), "cpp", Dict(key => "Renamed"); functions = Dict(k => "chosen_fn"))
            @test (k, _tr_defines(t, "chosen_fn")) == (k, true)
        end
    end

    # The plan alone, over types spelled as DWARF and the demangler spell them.
    plan(types, renames; kw...) = _TR_W._type_name_plan(
        Dict{String,Any}("struct_definitions" => Dict{String,Any}(types), (String(k) => v for (k, v) in kw)...), :cpp; renames)
    rec(scope) = _tr_record(8, scope)
    named(p, names...) = _TR_W.with_type_names(() -> _TR_W._sanitize_cpp_type_name.(names), p)

    @testset "how an entry finds its type" begin
        types = ["vec<3, float, (glm::qualifier)0>" => rec("glm"), "vec<4, float, (glm::qualifier)0>" => rec("glm"), "Box<int *>" => rec("")]
        old = _TR_W._sanitize_cpp_type_name("vec<3, float, (glm::qualifier)0>")
        for key in ("vec<3, float, (glm::qualifier)0>", "glm::vec<3, float, (glm::qualifier)0>", "glm::vec<3,*", old, "glm_" * old)
            p = plan(types, Dict(key => "Vec3"))
            @test (key, named(p, types[1][1], old, "Vec3")) == (key, ("Vec3", "Vec3", "Vec3"))
            @test named(p, types[2][1]) == (_TR_W._sanitize_cpp_type_name(types[2][1]),)
            _TR_W.with_type_names(p) do
                @test _TR_W._renamed_type("glm::vec<3, float, (glm::qualifier)0>") == "Vec3"
                @test _TR_W._renamed_type("vec<3, float, (glm::qualifier)0>") === nothing       # another class's, perhaps
                @test _TR_W._with_renamed_types("std::map<int, const glm::vec<3, float, (glm::qualifier)0> *>") == "std::map<int, const Vec3 *>"
            end
        end
        _TR_W.with_type_names(plan(types, Dict("Box<int*>" => "IntBox"))) do
            @test _TR_W._sanitize_cpp_type_name("Box<int *>") == "IntBox"
            # A constructor and destructor are named after the class; so is a conversion to a scoped type.
            @test _TR_W._renamed_member("Box<int*>", "Box") == ("IntBox", "IntBox")
            @test _TR_W._renamed_member("Box<int*>", "Box<long>") == ("IntBox", "IntBox<long>")
            @test _TR_W._renamed_member("Box<int*>", "~Box") == ("IntBox", "~IntBox")
            @test _TR_W._renamed_member("Box<int*>::operator ns", "T") == ("IntBox::operator ns", "T")
            @test _TR_W._renamed_member("Box<long*>", "get") === nothing
        end
        # Two C++ types of one Julia name, one renamed: each keeps its own.
        (a, b) = ("function<void (Item &)>", "function<void (Item &&)>")
        @test _TR_W._sanitize_cpp_type_name(a) == _TR_W._sanitize_cpp_type_name(b)
        p = plan([a => rec("std"), b => rec("std")], Dict("function<void (Item&&)>" => "Take"))
        @test named(p, a, b) == (_TR_W._sanitize_cpp_type_name(a), "Take")
        # No entry: the sanitizers ask nothing and answer as always.
        @test isempty(plan(types, Dict{String,String}()).renames.chosen)
    end

    @testset "older names of a renamed type are not kept" begin
        defs = Dict{String,Any}("Outer" => rec("ns"), "Inner" => rec("ns::Outer"),
                                "ns::Old" => merge(rec("ns"), Dict{String,Any}("bare_name" => "Old", "legacy_name" => "Old")))
        s = _TR_W._sanitize_cpp_type_name
        both(f) = (f(), _TR_W.with_type_names(f, plan(defs, Dict("Inner" => "Part", "ns::Old" => "New"))))
        emitted = ("Outer", "Inner", "ns_Old", "Part", "New")
        @test both(() -> _TR_W._nested_type_aliases(defs, emitted, s, ())) == (["ns_Outer_Inner" => "Inner"], [])
        @test both(() -> _TR_W._shared_name_aliases(defs, emitted, s, ())) == (["Old" => "ns_Old"], [])
        @test both(() -> _TR_W._legacy_derived_aliases(defs, s, [], ["Managedns_Old", "ManagedNew"])) == (["ManagedOld" => "Managedns_Old"], [])
        @test both(() -> _TR_W._legacy_enum_type_aliases(["old_" => "old", "raw_" => "Part"], ())) ==
              (["old_" => "old", "raw_" => "Part"], ["old_" => "old"])
        md = Dict{String,Any}("struct_definitions" => defs, "type_typedefs" => Dict{String,Any}("Inner" => Any["Inner"], "inner_t" => Any["Inner"]))
        @test _TR_W.with_type_names(() -> first(_TR_W._typedef_aliases(md, emitted, (), (), s)), plan(defs, Dict("Inner" => "Part"))) ==
              ["inner_t" => "Part"]
    end

    @testset "mistakes" begin
        types = ["A" => rec("n"), "B" => rec("n"), "Box<int>" => rec(""), "__enum__E" => _tr_enum("n", "RED" => 0)]
        err(renames; kw...) = _tr_error(() -> plan(types, renames; kw...))
        @test occursin("\"C\" = \"D\": matched no type", err(Dict("C" => "D")))
        @test occursin("it is a typedef of `A`: name that", err(Dict("a_t" => "D"); type_typedefs = Dict{String,Any}("a_t" => Any["A"])) )
        @test occursin("\"n::*\" = \"D\": matches 3 types, `A`, `B`, `E`", err(Dict("n::*" => "D")))
        @test occursin("gives `A` another name, `D`", err(Dict("A" => "D", "n::A" => "F")))
        @test occursin("gives it to `A` already", err(Dict("A" => "D", "B" => "D")))
        @test occursin("another type of the library is `B`", err(Dict("A" => "B")))
        @test occursin("another type of the library is `Box_int`", err(Dict("A" => "Box_int")))
        @test occursin("another type of the library is `B`", err(Dict("A" => "B", "B" => "A")))      # not a swap either
        @test occursin("an enumerator of the library is `RED`", err(Dict("A" => "RED")))
        for julias in ("String", "Matrix", "Int", "ccall")
            @test occursin("\"A\" = \"$julias\": the name cannot be used: Julia", err(Dict("A" => julias)))
        end
        both = err(Dict("C" => "D", "A" => "RED"))                       # all of them in one error
        @test occursin("2 entries", both) && occursin("\"C\"", both) && occursin("RED", both)

        wrapped(renames; kw...) = _tr_error(() -> _tr_wrap(_tr_c(), "c", renames; kw...))
        @test occursin("the wrapper's function for `loop_run` is `loop_run`", wrapped(Dict("loop_s" => "loop_run")))
        @test occursin("the wrapper itself binds `LIBRARY_PATH`", wrapped(Dict("loop_s" => "LIBRARY_PATH")))
        @test occursin("also bound as a", wrapped(Dict("loop_s" => "Loop"); functions = Dict("loop_run" => "Loop")))
    end
end
