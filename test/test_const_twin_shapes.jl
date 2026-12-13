#!/usr/bin/env julia
# test/test_const_twin_shapes.jl — the const/non-const pairs that dropping
# the `K` of `_ZNK…` did not find (2026-12-12).
#
# `_const_shadowed` leaves a `const` member out beside its twin that is not
# `const`, since C++ calls the twin on an object that is not `const`, which is
# every object a Julia caller holds (test_const_twins.jl). It found the twin by
# the `const` symbol with its `K` removed, and three shapes were missed, each
# leaving the `const` one bound by the dedup's "last wins":
#
#   1. A member function template: its symbol mangles its return type, which
#      differs in `const` (yaml-cpp's `Node::operator[]<Key>`: `m[1] = 5`
#      raised "invalid node" where C++ inserts).
#   2. A class parameter by value beside the same by `const&`
#      (nlohmann/json's `operator[](key_type)` beside `operator[](const
#      key_type&) const`: a missing key aborted the process).
#   3. Two different records returned (toml++'s and jsoncpp's `iterator
#      begin()` beside `const_iterator begin() const`), kept on purpose by
#      the old rule, whose reason (the `const` one gives a value) holds only
#      where the `const` one gives a value Julia has natively (a scalar or
#      enum, text, a vector, a tuple) and the twin does not: a scalar beside
#      a reference or beside a proxy record keeps the `const` one.
#
# The twin is now found by the demangled member (`_member_form`): qualified
# name without return type, parameters, qualifiers. No toolchain: the rule on
# synthetic rows, then the C++ generator on synthetic metadata.
#
# Negative check: in `_const_shadowed`, key the twin on `"_ZN" * sym[5:end]`
# again (or make it return an empty set): "a member function template", "a
# class by value beside by const&" and "two records" fail, and so do the
# thunks the generator names at the end.

using Test
using Libdl
using RepliBuild

const _CS_W = RepliBuild.Wrapper

function _cs_func(name, mangled, params; class = "ns::Table", ret = ("void", "Cvoid"), default = nothing)
    f = Dict{String,Any}(
        "name" => name, "mangled" => mangled, "demangled" => something(_CS_W._demangle(mangled), "$class::$name"),
        "class" => class, "is_method" => true, "is_vararg" => false, "is_noexcept" => false,
        "exported" => true, "has_object_pointer" => true,
        "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j) for (n, c, j) in params],
        "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))
    default === nothing || (f["default_arguments"] = Dict{String,Any}("of" => default[1], "omitted" => default[2]))
    return f
end

const _CS_THIS = ("this", "Table*", "Ptr{Table}")
const _CS_CTHIS = ("this", "const Table*", "Ptr{Table}")

@testset "const twins the symbol did not pair" begin
    S = (fs; reads = _ -> false, kw...) -> _CS_W._const_shadowed(fs, reads; kw...)

    @testset "the member a symbol is" begin
        F = _CS_W._member_form
        # a template's return type is not part of what it is
        a = F("_ZN2ct3Bag2atIiEENS_4SlotERKT_")
        b = F("_ZNK2ct3Bag2atIiEEKNS_4SlotERKT_")
        @test a.key == b.key && !a.isconst && b.isconst
        @test a.key[1] == "ct::Bag::at<int>"
        # a class by value and by const& are one parameter; a scalar and a pointer are not
        @test F("_ZN2ns5Table6lookupENS_3KeyE").key == F("_ZNK2ns5Table6lookupERKNS_3KeyE").key
        @test F("_ZN2ns5Table4findEi").key != F("_ZNK2ns5Table4findERKi").key
        @test F("_ZN2ns5Table4seekEPKNS_3KeyE").key != F("_ZN2ns5Table4seekERKPKNS_3KeyE").key
        # ref-qualifiers are part of it, const is the flag
        @test F("_ZNKR2ns5Table3getEv").key == F("_ZNR2ns5Table3getEv").key
        @test F("_ZNKR2ns5Table3getEv").key != F("_ZNO2ns5Table3getEv").key
        @test F("_ZNKR2ns5Table3getEv").isconst
        # a symbol with no parameter list of its own
        @test F("not_a_symbol") === nothing
    end

    @testset "a member function template" begin
        # yaml-cpp's shape: `const Slot at<K>(const K&) const` beside `Slot at<K>(const K&)`
        at  = _cs_func("at<int>", "_ZN2ct3Bag2atIiEENS_4SlotERKT_",
                       [("this", "Bag*", "Ptr{Bag}"), ("k", "const int&", "Ref{Cint}")];
                       class = "ct::Bag", ret = ("Slot", "Slot"))
        atc = _cs_func("at<int>", "_ZNK2ct3Bag2atIiEEKNS_4SlotERKT_",
                       [("this", "const Bag*", "Ptr{Bag}"), ("k", "const int&", "Ref{Cint}")];
                       class = "ct::Bag", ret = ("const Slot", "Any"))
        @test S(Any[at, atc]) == Set(["_ZNK2ct3Bag2atIiEEKNS_4SlotERKT_"])
        @test S(Any[atc, at]) == Set(["_ZNK2ct3Bag2atIiEEKNS_4SlotERKT_"])
        ref  = _cs_func("ref<int>", "_ZN2ct3Bag3refIiEERiRKT_",
                        [("this", "Bag*", "Ptr{Bag}"), ("k", "const int&", "Ref{Cint}")];
                        class = "ct::Bag", ret = ("int&", "Ptr{Cint}"))
        refc = _cs_func("ref<int>", "_ZNK2ct3Bag3refIiEERKiRKT_",
                        [("this", "const Bag*", "Ptr{Bag}"), ("k", "const int&", "Ref{Cint}")];
                        class = "ct::Bag", ret = ("const int&", "Ptr{Cint}"))
        @test S(Any[ref, refc]) == Set(["_ZNK2ct3Bag3refIiEERKiRKT_"])
        # another instance is another member
        other = _cs_func("at<long>", "_ZN2ct3Bag2atIlEENS_4SlotERKT_",
                         [("this", "Bag*", "Ptr{Bag}"), ("k", "const long&", "Ref{Clong}")];
                         class = "ct::Bag", ret = ("Slot", "Slot"))
        @test isempty(S(Any[other, atc]))
    end

    @testset "a class by value beside by const&" begin
        # nlohmann/json's shape: `T& lookup(Key)` beside `const T& lookup(const Key&) const`
        l  = _cs_func("lookup", "_ZN2ns5Table6lookupENS_3KeyE", [_CS_THIS, ("key", "Key", "Key")];
                      ret = ("Cell&", "Ptr{Cell}"))
        lc = _cs_func("lookup", "_ZNK2ns5Table6lookupERKNS_3KeyE", [_CS_CTHIS, ("key", "const Key&", "Ref{Key}")];
                      ret = ("const Cell&", "Ptr{Cell}"))
        @test S(Any[l, lc]) == Set(["_ZNK2ns5Table6lookupERKNS_3KeyE"])
        # ...not where `Key` is an enum: by value and by const& are two Julia methods
        @test isempty(S(Any[l, lc]; is_enum = t -> t == "Key"))
        # ...nor for a scalar
        f  = _cs_func("find", "_ZN2ns5Table4findEi", [_CS_THIS, ("k", "int", "Cint")]; ret = ("Cell&", "Ptr{Cell}"))
        fc = _cs_func("find", "_ZNK2ns5Table4findERKi", [_CS_CTHIS, ("k", "const int&", "Ref{Cint}")];
                      ret = ("const Cell&", "Ptr{Cell}"))
        @test isempty(S(Any[f, fc]))
        # parameters the DWARF spells differently (a typedef) are the symbol's one type
        z  = _cs_func("row", "_ZN2ns5Table3rowEm", [_CS_THIS, ("i", "size_type", "Csize_t")]; ret = ("Cell&", "Ptr{Cell}"))
        zc = _cs_func("row", "_ZNK2ns5Table3rowEm", [_CS_CTHIS, ("i", "unsigned long", "Culong")];
                      ret = ("const Cell&", "Ptr{Cell}"))
        @test S(Any[z, zc]) == Set(["_ZNK2ns5Table3rowEm"])
    end

    @testset "two records returned" begin
        # `iterator begin()` beside `const_iterator begin() const`: two values, and C++ calls the first
        b  = _cs_func("begin", "_ZN2ns5Table5beginEv", [_CS_THIS]; ret = ("iterator", "iterator"))
        bc = _cs_func("begin", "_ZNK2ns5Table5beginEv", [_CS_CTHIS]; ret = ("const_iterator", "const_iterator"))
        @test S(Any[b, bc]) == Set(["_ZNK2ns5Table5beginEv"])
        # two addresses of two types
        p  = _cs_func("node", "_ZN2ns5Table4nodeEv", [_CS_THIS]; ret = ("Node&", "Ptr{Node}"))
        pc = _cs_func("node", "_ZNK2ns5Table4nodeEv", [_CS_CTHIS]; ret = ("const Node*", "Ptr{Node}"))
        @test S(Any[p, pc]) == Set(["_ZNK2ns5Table4nodeEv"])
        # the value beside its address keeps the const one
        v  = _cs_func("peek", "_ZN2ns5Table4peekEi", [_CS_THIS, ("k", "int", "Cint")]; ret = ("long&", "Ptr{Clong}"))
        vc = _cs_func("peek", "_ZNK2ns5Table4peekEi", [_CS_CTHIS, ("k", "int", "Cint")]; ret = ("long", "Clong"))
        @test isempty(S(Any[v, vc]))
        # a scalar beside a proxy record (`bool operator[](size_t) const` beside
        # `reference operator[](size_t)`): the scalar is what Julia uses directly
        x  = _cs_func("flag", "_ZN2ns5Table4flagEi", [_CS_THIS, ("k", "int", "Cint")]; ret = ("Bit", "Bit"))
        xc = _cs_func("flag", "_ZNK2ns5Table4flagEi", [_CS_CTHIS, ("k", "int", "Cint")]; ret = ("bool", "Bool"))
        @test isempty(S(Any[x, xc]))
        # ...decided by what the record IS, not its spelling: a name that is an enum of the
        # library is a native value, so an enum beside a proxy record also keeps the const one
        ex  = _cs_func("mode", "_ZN2ns5Table4modeEv", [_CS_THIS]; ret = ("ModeRef", "ModeRef"))
        exc = _cs_func("mode", "_ZNK2ns5Table4modeEv", [_CS_CTHIS]; ret = ("Mode", "Mode"))
        enum_structs = Dict{String,Any}("__enum__Mode" => Dict{String,Any}("julia_type" => "Cint"))
        @test isempty(S(Any[ex, exc]; structs = enum_structs))
        @test S(Any[ex, exc]) == Set(["_ZNK2ns5Table4modeEv"])   # unknown to the tables: an object, a pair
        # ...a record by value beside a pointer or a reference: the record, as before
        o  = _cs_func("probe", "_ZN2ns5Table5probeEv", [_CS_THIS]; ret = ("Cell*", "Ptr{Cell}"))
        oc = _cs_func("probe", "_ZNK2ns5Table5probeEv", [_CS_CTHIS]; ret = ("Cell", "Cell"))
        @test isempty(S(Any[o, oc]))
        q  = _cs_func("pairs", "_ZN2ns5Table5pairsEv", [_CS_THIS]; ret = ("Cells&", "Ptr{Cells}"))
        qc = _cs_func("pairs", "_ZNK2ns5Table5pairsEv", [_CS_CTHIS]; ret = ("const Cells", "Cells"))
        @test isempty(S(Any[q, qc]))
        # ...two native values (a scalar beside a scalar): the twin
        w  = _cs_func("width", "_ZN2ns5Table5widthEv", [_CS_THIS]; ret = ("long", "Clong"))
        wc = _cs_func("width", "_ZNK2ns5Table5widthEv", [_CS_CTHIS]; ret = ("int", "Cint"))
        @test S(Any[w, wc]) == Set(["_ZNK2ns5Table5widthEv"])
        # ...an address on the const side: the twin, whatever it returns
        a  = _cs_func("head", "_ZN2ns5Table4headEv", [_CS_THIS]; ret = ("Cell", "Cell"))
        ac = _cs_func("head", "_ZNK2ns5Table4headEv", [_CS_CTHIS]; ret = ("const Cell*", "Ptr{Cell}"))
        @test S(Any[a, ac]) == Set(["_ZNK2ns5Table4headEv"])
        # ...and where the wrapper refuses the twin and not the const one, the const one stays
        @test isempty(S(Any[b, bc]; callable = f -> f !== b))
        @test S(Any[b, bc]; callable = _ -> false) == Set(["_ZNK2ns5Table5beginEv"])
    end

    @testset "a default-argument entry point of a template pair" begin
        g  = _cs_func("put<int>", "_ZN2ct3Bag3putIiEENS_4SlotERKT_i",
                      [("this", "Bag*", "Ptr{Bag}"), ("k", "const int&", "Ref{Cint}"), ("n", "int", "Cint")];
                      class = "ct::Bag", ret = ("Slot", "Slot"))
        gc = _cs_func("put<int>", "_ZNK2ct3Bag3putIiEEKNS_4SlotERKT_i",
                      [("this", "const Bag*", "Ptr{Bag}"), ("k", "const int&", "Ref{Cint}"), ("n", "int", "Cint")];
                      class = "ct::Bag", ret = ("const Slot", "Any"))
        d  = _cs_func("put<int>", "_ZN18replibuild_default2d1EPN2ct3BagERKi",
                      [("this", "Bag*", "Ptr{Bag}"), ("k", "const int&", "Ref{Cint}")];
                      class = "ct::Bag", ret = ("Slot", "Slot"), default = ("_ZN2ct3Bag3putIiEENS_4SlotERKT_i", 1))
        dc = _cs_func("put<int>", "_ZN18replibuild_default2d0EPKN2ct3BagERKi",
                      [("this", "const Bag*", "Ptr{Bag}"), ("k", "const int&", "Ref{Cint}")];
                      class = "ct::Bag", ret = ("const Slot", "Any"), default = ("_ZNK2ct3Bag3putIiEEKNS_4SlotERKT_i", 1))
        @test S(Any[g, gc, d, dc]) ==
              Set(["_ZNK2ct3Bag3putIiEEKNS_4SlotERKT_i", "_ZN18replibuild_default2d0EPKN2ct3BagERKi"])
    end

    @testset "the wrapper calls the twin that is not const" begin
        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "consttwinshapes"
        root = "$(escape_string(dir))"
        [wrap]
        language = "cpp"
        [types]
        strictness = "warn"
        allow_unknown_structs = true
        [cache]
        enabled = false
        """)
        cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
        libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
        rec(name, members) = Dict{String,Any}(
            "name" => name, "kind" => "struct", "byte_size" => string("0x", string(8 * length(members), base = 16)),
            "members" => Any[Dict{String,Any}("name" => m, "c_type" => "long", "julia_type" => "Clong",
                                              "offset" => string("0x", string(8 * (i - 1), base = 16)), "size" => 8)
                             for (i, m) in enumerate(members)])
        meta = Dict{String,Any}(
            "functions" => Any[
                _cs_func("at<int>", "_ZN2ns5Table2atIiEERNS_4CellERKT_", [_CS_THIS, ("k", "const int&", "Ref{Cint}")];
                         ret = ("Cell&", "Ptr{Cell}")),
                _cs_func("at<int>", "_ZNK2ns5Table2atIiEERKNS_4CellERKT_", [_CS_CTHIS, ("k", "const int&", "Ref{Cint}")];
                         ret = ("const Cell&", "Ptr{Cell}")),
                _cs_func("begin", "_ZN2ns5Table5beginEv", [_CS_THIS]; ret = ("Iter", "Iter")),
                _cs_func("begin", "_ZNK2ns5Table5beginEv", [_CS_CTHIS]; ret = ("ConstIter", "ConstIter")),
                _cs_func("lookup", "_ZN2ns5Table6lookupENS_3KeyE", [_CS_THIS, ("key", "Key", "Key")];
                         ret = ("Cell&", "Ptr{Cell}")),
                _cs_func("lookup", "_ZNK2ns5Table6lookupERKNS_3KeyE", [_CS_CTHIS, ("key", "const Key&", "Ref{Key}")];
                         ret = ("const Cell&", "Ptr{Cell}")),
                _cs_func("peek", "_ZN2ns5Table4peekEi", [_CS_THIS, ("k", "int", "Cint")]; ret = ("long&", "Ptr{Clong}")),
                _cs_func("peek", "_ZNK2ns5Table4peekEi", [_CS_CTHIS, ("k", "int", "Cint")]; ret = ("long", "Clong")),
                _cs_func("flag", "_ZN2ns5Table4flagEi", [_CS_THIS, ("k", "int", "Cint")]; ret = ("Bit", "Bit")),
                _cs_func("flag", "_ZNK2ns5Table4flagEi", [_CS_CTHIS, ("k", "int", "Cint")]; ret = ("bool", "Bool")),
            ],
            "globals" => Dict{String,Any}(),
            "struct_definitions" => Dict{String,Any}("Cell" => rec("Cell", ["value"]), "Table" => rec("Table", ["a", "b"]),
                                                     "Iter" => rec("Iter", ["p"]), "ConstIter" => rec("ConstIter", ["p"]),
                                                     "Key" => rec("Key", ["k"]), "Bit" => rec("Bit", ["owner", "key"])),
            "record_abi" => Dict{String,Any}())
        res = _CS_W.generate_introspective_module_cpp(cfg, libref, meta, "ConstTwinShapes",
                                                      _CS_W.create_type_registry(cfg), true)
        code = res[1]
        needed = res[2]
        thunks(name) = begin
            out = String[]
            for m in eachmatch(Regex("^function ns_Table_" * name * "\\([^\\n]*\\n(.*?)^end", "ms"), code)
                append!(out, String[String(t.captures[1]) for t in eachmatch(r"_mlir_ciface_(\w+?)_thunk", m.captures[1])])
            end
            unique(out)
        end
        @test thunks("at_int") == ["_ZN2ns5Table2atIiEERNS_4CellERKT_"]
        @test thunks("begin") == ["_ZN2ns5Table5beginEv"]
        @test thunks("lookup") == ["_ZN2ns5Table6lookupENS_3KeyE"]
        @test thunks("peek") == ["_ZNK2ns5Table4peekEi"]          # the value, as before
        @test thunks("flag") == ["_ZNK2ns5Table4flagEi"]          # the scalar beside a proxy record
        for s in ("_ZNK2ns5Table2atIiEERKNS_4CellERKT_", "_ZNK2ns5Table5beginEv", "_ZNK2ns5Table6lookupERKNS_3KeyE")
            @test (s, occursin(s, code), s in needed) == (s, false, false)
        end
        @test "_ZNK2ns5Table4peekEi" in needed
    end
end
