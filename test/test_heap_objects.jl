#!/usr/bin/env julia
# test/test_heap_objects.jl — C++ objects made from Julia with `new`: the
# forced unit's heap rows (Compiler._heap_constructor_plan, `_heap_line`, the
# plain-data refusal, the delete rows), the identity a kept row takes in the
# metadata (`_apply_heap_identity!`), and how the wrapper spells a reference
# its owning type passes at (`_by_address_ctype`'s `managed_ref`).
# Toolchain-free. test_graph_units_live.jl builds, wraps and calls them.

using Test
using Libdl
using RepliBuild

const HO = RepliBuild.Compiler
const HW = RepliBuild.Wrapper

# A C++ wrapper generated from synthetic metadata: one library function, one
# enum, a struct `Box` and, with `heap`, `heap` rows that make a Box with
# `new` (`_rb_new_Box`, k ints each). Returns the module's text and its export
# list, in order.
function _ho_wrap(heap::Int)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "heapexports"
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
    int(n) = Dict{String,Any}("name" => n, "julia_type" => "Cint", "c_type" => "int")
    fn(name, mangled, params; extra...) = merge(Dict{String,Any}(
        "name" => name, "mangled" => mangled, "demangled" => name, "class" => "",
        "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true,
        "exported" => true, "has_object_pointer" => false, "parameters" => Any[params...],
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint", "size" => 4)),
        Dict{String,Any}(String(k) => v for (k, v) in extra))
    functions = Any[fn("takes", "_Z5takesi", [int("x")])]
    for k in 0:heap-1
        push!(functions, fn("_rb_new_Box", "_ZN14replibuild_new2n$(k)E" * (k == 0 ? "v" : "i"^k),
                            [int("a$i") for i in 1:k];
                            return_type = Dict{String,Any}("c_type" => "Box*", "julia_type" => "Ptr{Box}", "size" => 8),
                            heap_constructor = Dict{String,Any}("class" => "Box", "omitted" => 0,
                                                                "of" => "_ZN3BoxC4E" * (k == 0 ? "v" : "i"^k))))
    end
    ent(n, v) = Dict{String,Any}("name" => n, "value" => v)
    meta = Dict{String,Any}(
        "functions" => functions,
        "globals" => Dict{String,Any}(), "function_pointer_typedefs" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}(
            "Box" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x4",
                "members" => Any[Dict{String,Any}("name" => "v", "c_type" => "int", "julia_type" => "Cint",
                                                  "offset" => "0x0", "size" => 4)]),
            "__enum__Mode" => Dict{String,Any}("kind" => "enum", "underlying_type" => "int", "julia_type" => "Cint",
                "byte_size" => "0x4", "enumerators" => Any[ent("MODE_A", 0), ent("MODE_B", 1)])),
        "heap_constructors" => Dict{String,Any}(
            "deleters" => heap == 0 ? Dict{String,Any}() :
                Dict{String,Any}("Box" => "_ZN16replibuild_force3delI3BoxEEvPT_")))
    libref = Sys.iswindows() ? Libdl.dlpath("msvcrt") :
             abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    local res
    Test.collect_test_logs() do
        res = HW.generate_introspective_module_cpp(cfg, libref, meta, "HeapExports", HW.create_type_registry(cfg), false)
    end
    code = res isa AbstractString ? String(res) : String(first(res))
    exports = String[]
    for m in eachmatch(r"^export (.+)$"m, code)
        append!(exports, strip.(split(m.captures[1], ",")))
    end
    return (code, exports)
end

@testset "Objects made with new" begin
    hdr = ["/src/lib/include/lib.h"]
    def(; kw...) = merge(Dict{String,Any}("kind" => "class", "decl_files" => hdr),
                         Dict{String,Any}(String(k) => v for (k, v) in kw))
    ctor(sym; acc = "public", artificial = false, deleted = false) =
        Dict{String,Any}("symbol" => sym, "accessibility" => acc, "artificial" => artificial, "deleted" => deleted)
    sd = Dict{String,Any}("Node" => def(), "Plain" => def(), "Tool" => def(toolchain = true),
                          "Twice" => def(conflict = true))
    ra = Dict{String,Any}(
        "Node" => Dict{String,Any}("constructors" => [
            ctor("_ZN2gu4NodeC4Eii"),                           # Node(int, int): (int) is also a row
            ctor("_ZN2gu4NodeC4Ei"; acc = "private"),           # private: no row, but its list is a sibling's
            ctor("_ZN2gu4NodeC4ERKS0_"; artificial = true),     # the implicit copy: no row
            ctor("_ZN2gu4NodeC4Ed"; deleted = true),
            ctor("_ZN2gu4NodeC4IiEET_")]),                      # a constructor template
        "Plain" => Dict{String,Any}("constructors" => [ctor("_ZN2gu5PlainC4Ev"; artificial = true)]),
        "Tool" => Dict{String,Any}("constructors" => [ctor("_ZNSt4ToolC4Ev")]),
        "Twice" => Dict{String,Any}("constructors" => [ctor("_ZN2gu5TwiceC4Ev")]))
    dm = Dict("_ZN2gu4NodeC4Eii" => "gu::Node::Node(int, int)", "_ZN2gu4NodeC4Ei" => "gu::Node::Node(int)",
              "_ZN2gu4NodeC4ERKS0_" => "gu::Node::Node(gu::Node const&)", "_ZN2gu4NodeC4Ed" => "gu::Node::Node(double)",
              "_ZN2gu5PlainC4Ev" => "gu::Plain::Plain()", "_ZN2gu4NodeC4IiEET_" => "gu::Node::Node<int>(int)")
    plan = HO._heap_constructor_plan(sd, ra, Any[], String[]; demangle = s -> get(dm, s, nothing))
    rows = plan["candidates"]

    @testset "one row per public constructor and prefix" begin
        got = [(r["class"], r["parameters"], r["omitted"]) for r in rows]
        # Node(int, int), Node(int, int) less one is Node(int): the private
        # Node(int)'s own list, so that call is not this row's; less two is Node().
        @test got == [("Node", ["int", "int"], 0), ("Node", String[], 2), ("Plain", String[], 0)]
        @test [r["id"] for r in rows] == collect(0:length(rows) - 1)
        @test rows[1]["type"] == "gu::Node" && rows[1]["headers"] == hdr && rows[1]["symbol"] == "_ZN2gu4NodeC4Eii"
        # An excluded constructor has no row.
        ex = HO._heap_constructor_plan(sd, ra, Any[], ["*NodeC*"]; demangle = s -> get(dm, s, nothing))
        @test all(r -> r["class"] != "Node", ex["candidates"])
    end

    @testset "a row's line, a class's delete, and tracing them" begin
        l = HO._heap_line(rows[1])
        @test l == "namespace replibuild_new { replibuild_force::heap_object<gu::Node>::replibuild_heap_type n0(" *
                   "replibuild_force::id<int> a0, replibuild_force::id<int> a1) { return new gu::Node(" *
                   "static_cast<replibuild_force::id<int>&&>(a0), static_cast<replibuild_force::id<int>&&>(a1)); } }" *
                   "   // _ZN2gu4NodeC4Eii less 0"
        @test HO._heap_line(rows[2]) ==
              "namespace replibuild_new { replibuild_force::heap_object<gu::Node>::replibuild_heap_type n1() { return new gu::Node(); } }" *
              "   // _ZN2gu4NodeC4Eii less 2"
        @test HO._heap_del_line("gu::Node") == "template void replibuild_force::del<gu::Node>(gu::Node*);   // delete gu::Node"
        text = HO._inline_ctor_unit_text(hdr, Any[], Any[], Any[], rows, ["gu::Node"])
        @test occursin("replibuild_plain_data", text)                 # the plain-data refusal
        @test occursin("template <class T> void del(T* p) { delete p; }", text)
        @test occursin("template <class T> using id = T;", text)       # heap rows spell their types through id
        traced = HO._unit_row_of_line(text)
        @test sort([v for v in values(traced)]) == [(:del, 1), (:heap, 1), (:heap, 2), (:heap, 3)]
        lines = split(text, '\n')
        for (ln, (k, i)) in traced
            k === :heap && @test endswith(lines[ln], "// $(rows[i]["symbol"]) less $(rows[i]["omitted"])")
        end
        # Without heap rows the unit is what it was.
        @test HO._inline_ctor_unit_text(hdr, Any[], Any[], Any[]) == HO._inline_ctor_unit_text(hdr, Any[], Any[])
        # The unit's own definitions with external linkage include the heap rows'.
        @test HO._is_forced_unit_own("_ZN14replibuild_new2n0Eii")
        @test HO._is_forced_unit_own("_ZN18replibuild_default2d3EPN2gu4NodeE")
        @test !HO._is_forced_unit_own("_ZN2gu4NodeC2Eii")
    end

    @testset "a kept row's identity" begin
        @test HO._heap_function_name("Node") == "_rb_new_Node"
        @test HO._heap_function_name("Holder<int *>") == "_rb_new_Holder_int___"
        p(name, c) = Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => "Cint")
        target = Dict{String,Any}("mangled" => "_ZN2gu4NodeC2Eii", "name" => "Node", "class" => "gu::Node",
                                  "has_object_pointer" => true, "parameters_source" => "dwarf",
                                  "parameters" => Any[p("this", "Node*"), p("v", "int"), p("tag", "int")])
        n0 = Dict{String,Any}("mangled" => "_ZN14replibuild_new2n0Eii", "name" => "_rb_new_Node",
                              "parameters_source" => "dwarf", "parameters" => Any[p("a0", "int"), p("a1", "int")])
        n1 = Dict{String,Any}("mangled" => "_ZN14replibuild_new2n1Ev", "name" => "_rb_new_Node",
                              "parameters_source" => "inferred", "return_type_source" => "dwarf", "parameters" => Any[])
        bad = Dict{String,Any}("mangled" => "_ZN14replibuild_new2n9Ei", "name" => "_rb_new_Node",
                               "parameters_source" => "dwarf", "parameters" => Any[p("a0", "int")])
        fns = Any[target, n0, n1, bad]
        bound = Dict{String,Any}(n0["mangled"] => rows[1], n1["mangled"] => rows[2],
                                 bad["mangled"] => rows[1])            # its list is not the row's
        HO._apply_heap_identity!(fns, bound)
        @test [f["mangled"] for f in fns] == [target["mangled"], n0["mangled"], n1["mangled"]]
        @test [q["name"] for q in n0["parameters"]] == ["v", "tag"]   # the constructor's own names
        @test n0["has_object_pointer"] == false && n1["has_object_pointer"] == false
        @test n0["heap_constructor"] == Dict{String,Any}("of" => "_ZN2gu4NodeC4Eii", "omitted" => 0, "class" => "Node")
        @test n1["heap_constructor"]["omitted"] == 2
        before = deepcopy(fns)
        @test HO._apply_heap_identity!(fns, Dict{String,Any}()) == before
    end

    @testset "a reference to a class made with new takes its owning type" begin
        @test HW._by_address_ctype("Ref{Node}", "gu::Node const&"; managed_ref = "ManagedNode") ==
              "Union{Ref{Node}, ManagedNode}"
        @test HW._by_address_ctype("Ref{Node}", "gu::Node const&") == "Ref{Node}"
        @test HW._by_address_ctype("Ptr{Node}", "gu::Node*"; managed_ref = "ManagedNode") == "Ptr{Node}"
        # Beside a held object's own forms.
        @test HW._by_address_ctype("Ref{Node}", "gu::Node const&"; owned_class_ref = true, managed_ref = "ManagedNode") ==
              "Union{Ref{Node}, RepliBuild.CxxObjects.Owned{Node}, Base.RefValue{RepliBuild.CxxObjects.Owned{Node}}, ManagedNode}"
    end

    @testset "the build's delete gives a returned pointer no owning form" begin
        # `llama_model_get_vocab` returns the model's own vocabulary: the
        # delete compiled for `ManagedLabel(args...)` must not adopt it.
        safe(d) = HW._managed_safe_wrapper("get_label", "", String[], "Ptr{Label}", d, Dict{String,Any}())
        @test safe(Dict("Label" => "delete")) === nothing
        @test safe(Dict("Label" => "gu::Label::~Label()")) !== nothing      # the library's deleting destructor
        @test safe(Dict("Label" => "gu::free_label(gu::Label*)")) !== nothing
    end

    @testset "the export list: no `_rb_` name, enums where they were" begin
        # The enum exports are put in after the library's functions, at a
        # position taken before the struct names are added. With the `_rb_`
        # names removed AFTER that position was taken, it went stale: past
        # the end when more of them stood before it than names after it
        # (ROOT's Hist, 1,037 rows: a BoundsError, no wrapper), and enums
        # out of place otherwise.
        (_, plain) = _ho_wrap(0)
        (code, made) = _ho_wrap(12)          # more `_rb_` rows than names after the position
        @test occursin("ManagedBox(args...) = ManagedBox(_rb_new_Box(args...))", code)
        @test !any(startswith("_rb_"), made)
        # Without the rows' own names, the order is the one without `new` rows.
        @test filter(!in(setdiff(made, plain)), made) == plain
        @test findfirst(==("Mode"), made) == findfirst(==("takes"), made) + 1
        @test "ManagedBox" in made
        # Fewer rows than names after the position: no error, and the enums
        # went in that many names late.
        (_, few) = _ho_wrap(2)
        @test filter(!in(setdiff(few, plain)), few) == plain
        @test findfirst(==("Mode"), few) == findfirst(==("takes"), few) + 1
    end
end
