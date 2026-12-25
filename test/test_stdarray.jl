# test/test_stdarray.jl — a Julia tuple where C++ takes a `std::array`
# (2026-12-08). Toolchain-free: metadata and IR shaped like what clang 23 writes.
#
# One rule, in four places:
#
#   * A type that MAY be a fixed array (a `std::array`) is nominated by
#     `FunctionGen.fixed_array_key`, by its name alone, at a parameter or a
#     return; a `std::vector` whose name names one has its leaf asked about.
#   * The build puts it to its compiler (`OwnershipUnit`: a `fixed` row, an
#     array row's `leaf_fixed`, `FIXED_PREAMBLE`, `fixed_facts`,
#     `fixed_leaves`). Only a type the compiler says is N elements of one type
#     in the object itself is in the metadata's `ownership.fixed_arrays`, or
#     an array's `leaf.fixed`; a class named `array` that holds one more is
#     refused by those facts, never by its name.
#   * GeneratorCpp acts on that entry: a vector of them is a Julia vector of
#     `NTuple`s (`_array_plan`, `_fixed_julia_type`), and a position by value
#     or by any reference also takes a tuple or a `Ref` of one
#     (`_fixed_type_plan`, `_fixed_param_spelling`); where two overloads take
#     a tuple of as many elements, each takes its own exact one
#     (`_fixed_overload_positions`). What a function returns is what it was.
#   * `RepliBuild.CxxArrays` is what the wrapper calls (`fixed_tuple`,
#     `fixed_value`, `fixed_arg`, `fixed_out`).
#
# The element-name match also folds the case of an integer literal's suffix
# (`_same_type_spelling`): the compiler writes `std::array<double, 2ul>` where
# the debug information writes `array<double, 2UL>`.
#
# The live calls are devtests' test_stdarray_live.jl.

using Test
using RepliBuild

const _SA_FG = RepliBuild.JLCSIRGenerator.FunctionGen
const _SA_OU = RepliBuild.OwnershipUnit
const _SA_CA = RepliBuild.CxxArrays
const _SA_W = RepliBuild.Wrapper

_sa_vec(elem) = "vector<$elem, std::allocator<$elem> >"
const _SA_A2 = "array<double, 2UL>"
const _SA_I4 = "array<int, 4UL>"
const _SA_I2 = "array<int, 2UL>"
const _SA_VA2 = _sa_vec("std::$_SA_A2")
const _SA_LOOK = _sa_vec("sa::array<double, 2U>")

@testset "which types may be a fixed array" begin
    key = _SA_FG.fixed_array_key
    @test key(_SA_A2) == _SA_A2
    @test key("const $_SA_A2&") == _SA_A2
    @test key("$_SA_A2&") == _SA_A2
    @test key("$_SA_A2&&") == _SA_A2
    @test key("std::array<double, 2ul> const&") == "std::array<double, 2ul>"
    @test key("sa::array<double, 2U>") == "sa::array<double, 2U>"
    @test key("array<std::array<double, 3UL>, 3UL>") == "array<std::array<double, 3UL>, 3UL>"
    # A pointer to one, a vector of them, anything else: none.
    @test key("const $_SA_A2*") === nothing
    @test key(_SA_VA2) === nothing
    @test key("my_array<int, 2>") === nothing
    @test key("int") === nothing
    # ...and a vector is no fixed array, nor a fixed array a vector.
    @test _SA_FG.array_key("const $_SA_A2&") === nothing
    @test _SA_FG.array_key("const $_SA_VA2&") == _SA_VA2
end

# A function row as the build writes one.
function _sa_fn(mangled, demangled, ret, params; name = "f", class = "sa")
    jret = ret == "int" ? "Cint" : ret == "double" ? "Cdouble" : ret == "void" ? "Cvoid" : ret == "long long" ? "Clonglong" :
           (endswith(ret, "&") || endswith(ret, "*")) ? "Ptr{Cvoid}" : ret
    return Dict{String,Any}(
        "name" => name, "mangled" => mangled, "demangled" => demangled, "class" => class,
        "is_method" => false, "is_vararg" => false, "is_noexcept" => false, "has_object_pointer" => false,
        "parameters_source" => "dwarf", "return_type_source" => "dwarf",
        "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j, "position" => i - 1)
                            for (i, (n, c, j)) in enumerate(params)],
        "return_type" => Dict{String,Any}("c_type" => ret, "julia_type" => jret))
end

const _SA_FNS = Any[
    _sa_fn("_ZN2sa4sum2ESt5arrayIdLm2EE", "sa::sum2(std::array<double, 2ul>)", "double",
           [("a", _SA_A2, _SA_A2)]; name = "sum2"),
    _sa_fn("_ZN2sa5isum4ERKSt5arrayIiLm4EE", "sa::isum4(std::array<int, 4ul> const&)", "long long",
           [("a", "const $_SA_I4&", "Ref{$_SA_I4}")]; name = "isum4"),
    _sa_fn("_ZN2sa5fill4ERSt5arrayIiLm4EEi", "sa::fill4(std::array<int, 4ul>&, int)", "void",
           [("a", "$_SA_I4&", "Ref{$_SA_I4}"), ("v", "int", "Cint")]; name = "fill4"),
    _sa_fn("_ZN2sa6originEv", "sa::origin()", _SA_A2, Tuple{String,String,String}[]; name = "origin"),
    _sa_fn("_ZN2sa5basisEi", "sa::basis(int)", "const array<double, 3UL>&", [("i", "int", "Cint")]; name = "basis"),
    _sa_fn("_ZN2sa4vsumERKSt6vectorISt5arrayIdLm2EESaIS2_EE",
           "sa::vsum(std::vector<std::array<double, 2ul>, std::allocator<std::array<double, 2ul> > > const&)", "double",
           [("v", "const $_SA_VA2&", "Ref{$_SA_VA2}")]; name = "vsum"),
    _sa_fn("_ZN2sa4pickERKSt5arrayIiLm2EE", "sa::pick(std::array<int, 2ul> const&)", "int",
           [("arg0", "const $_SA_I2&", "Ref{$_SA_I2}")]; name = "pick"),
    _sa_fn("_ZN2sa4pickERKSt5arrayIdLm2EE", "sa::pick(std::array<double, 2ul> const&)", "int",
           [("arg0", "const $_SA_A2&", "Ref{$_SA_A2}")]; name = "pick"),
    _sa_fn("_ZN2sa9lookalikeERKSt6vectorINS_5arrayIdLj2EEESaIS2_EE",
           "sa::lookalike(std::vector<sa::array<double, 2u>, std::allocator<sa::array<double, 2u> > > const&)", "double",
           [("v", "const $_SA_LOOK&", "Ref{$_SA_LOOK}")]; name = "lookalike")]

const _SA_STRUCTS = Dict{String,Any}(
    _SA_A2 => Dict{String,Any}("kind" => "struct", "byte_size" => "0x10", "scope" => "std", "scopes" => Any["std"], "toolchain" => true,
                               "members" => Any[Dict{String,Any}("name" => "_M_elems", "c_type" => "double[2]",
                                                                 "julia_type" => "NTuple{2, Cdouble}", "offset" => "0x0", "size" => 16)]),
    "array<double, 3UL>" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x18", "scope" => "std", "scopes" => Any["std"], "toolchain" => true,
                               "members" => Any[Dict{String,Any}("name" => "_M_elems", "c_type" => "double[3]",
                                                                 "julia_type" => "NTuple{3, Cdouble}", "offset" => "0x0", "size" => 24)]),
    "array<double, 2U>" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x18", "scope" => "sa", "scopes" => Any["sa"],
                               "members" => Any[Dict{String,Any}("name" => "e", "c_type" => "double[2]",
                                                                 "julia_type" => "NTuple{2, Cdouble}", "offset" => "0x0", "size" => 16),
                                                Dict{String,Any}("name" => "extra", "c_type" => "double",
                                                                 "julia_type" => "Cdouble", "offset" => "0x10", "size" => 8)]),
    "Pt" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x10", "scope" => "sa", "scopes" => Any["sa"],
                             "members" => Any[Dict{String,Any}("name" => "x", "c_type" => "double", "julia_type" => "Cdouble", "offset" => "0x0", "size" => 8),
                                              Dict{String,Any}("name" => "y", "c_type" => "double", "julia_type" => "Cdouble", "offset" => "0x8", "size" => 8)]))
const _SA_ABI = Dict{String,Any}(
    _SA_A2 => Dict{String,Any}("byte_size" => "0x10", "pass" => "value", "scope" => "std", "empty" => false),
    _SA_VA2 => Dict{String,Any}("byte_size" => "0x18", "pass" => "reference", "scope" => "std"),
    _SA_LOOK => Dict{String,Any}("byte_size" => "0x18", "pass" => "reference", "scope" => "std"))

@testset "the plan: a row per type that may be a fixed array" begin
    plan = _SA_OU.plan(_SA_FNS, _SA_STRUCTS, _SA_ABI)
    cands = plan["candidates"]
    keys_ = sort!(unique(String[c["key"] for c in cands]))
    @test keys_ == sort([_SA_A2, _SA_I4, _SA_I2, "array<double, 3UL>", _SA_VA2, _SA_LOOK])
    fixed = [c for c in cands if _SA_OU.row_kind(c) === :fixed]
    @test sort!(unique(String[c["key"] for c in fixed])) == sort([_SA_A2, _SA_I4, _SA_I2, "array<double, 3UL>"])
    # Filed under the type itself, and written for their facts alone: a
    # `std::array` of plain data is nothing C++ copies through an address.
    @test all(c -> c["fixed_key"] == c["key"] && get(c, "fixed_only", false) == true, fixed)
    @test all(c -> _SA_OU.row_helpers(c) == ("end", "copy", "move"), fixed)
    exprs(k) = String[c["expr"] for c in cands if c["key"] == k]
    # Named by the function that returns it, by a parameter's spelling (its
    # reference left on: the row cuts it), and by its own name.
    @test exprs(_SA_A2) == ["decltype(replibuild_force::own_args<>::m(&sa::origin))",
                            "std::array<double, 2ul> const&", "std::array<double, 2ul>", "std::$_SA_A2"]
    @test "std::array<int, 4ul> const&" in exprs(_SA_I4) && "std::array<int, 4ul>&" in exprs(_SA_I4)
    @test "std::$_SA_I4" in exprs(_SA_I4)
    @test all("<array>" in c["headers"] for c in fixed if startswith(c["expr"], "std::"))
    # A vector whose name names an array: its row asks about its leaf, the
    # library's own class named `array` included (the compiler decides).
    vecs = [c for c in cands if _SA_OU.row_kind(c) === :array]
    @test all(c -> get(c, "leaf_fixed", false) == true, vecs)
    @test all(_SA_OU.states_fixed, vcat(vecs, fixed))
    # With no `array<…>` anywhere, nothing is marked, and an array row is what it was.
    plain = _SA_OU.plan(Any[_sa_fn("_ZN2sa3sumERKSt6vectorIiSaIiEE", "sa::sum(std::vector<int, std::allocator<int> > const&)",
                                   "int", [("v", "const $(_sa_vec("int"))&", "Ref{$(_sa_vec("int"))}")]; name = "sum")],
                        Dict{String,Any}(), Dict{String,Any}())
    @test !isempty(plain["candidates"])
    @test !any(c -> haskey(c, "leaf_fixed") || haskey(c, "fixed"), plain["candidates"])
    # A pointer to one nominates nothing.
    ptr = _SA_OU.plan(Any[_sa_fn("_ZN2sa1pEPKSt5arrayIiLm4EE", "sa::p(std::array<int, 4ul> const*)", "int",
                                 [("a", "const $_SA_I4*", "Ptr{Cvoid}")]; name = "p")], Dict{String,Any}(), Dict{String,Any}())
    @test isempty(ptr["candidates"]) && isempty(ptr["skipped"])
end

@testset "the unit: the fixed-array block and its rows, only where there is one" begin
    plain = Dict{String,Any}("id" => 0, "key" => "Box", "expr" => "sa::Box", "from" => "its own name", "headers" => String[])
    arr = Dict{String,Any}("id" => 1, "key" => _sa_vec("int"), "expr" => "std::$(_sa_vec("int")) const&",
                           "from" => "parameter 1 of f", "headers" => String["<vector>"], "array" => true, "array_key" => _sa_vec("int"))
    arrf = Dict{String,Any}("id" => 2, "key" => _SA_VA2, "expr" => "std::$_SA_VA2 const&", "from" => "parameter 1 of g",
                            "headers" => String["<array>", "<vector>"], "array" => true, "array_key" => _SA_VA2, "leaf_fixed" => true)
    fix = Dict{String,Any}("id" => 3, "key" => _SA_I4, "expr" => "std::array<int, 4ul> const&", "from" => "parameter 1 of h",
                           "headers" => String["<array>"], "fixed" => true, "fixed_key" => _SA_I4, "fixed_only" => true)
    before = _SA_OU.unit_text(["<vector>"], Any[plain, arr])
    with = _SA_OU.unit_text(["<array>", "<vector>"], Any[plain, arr, arrf, fix])
    # A unit with no row that asks about a fixed array is the text it was.
    @test !occursin("fixed", before) && !occursin("FIXED", before)
    @test occursin(_SA_OU.FIXED_PREAMBLE, with)
    @test occursin("\nRB_OWN_ARRAY_ROW(1, std::$(_sa_vec("int")) const&)", with)
    @test occursin("\nRB_OWN_ARRAY_FIXED_ROW(2, std::$_SA_VA2 const&)   // parameter 1 of g\n", with)
    @test occursin("\nRB_OWN_FIXED_ROW(3, std::array<int, 4ul> const&)   // parameter 1 of h\n", with)
    # After the array block, whose macros its array row uses.
    @test findfirst(_SA_OU.ARRAY_PREAMBLE, with).start < findfirst(_SA_OU.FIXED_PREAMBLE, with).start
    @test sort!(collect(values(_SA_OU.row_of_line(with)))) == [0, 1, 2, 3]
    # The block brings no header but <cstddef>, compiles no function, and
    # states the convention the generator reads.
    @test [m.captures[1] for m in eachmatch(r"#include\s*<([^>]+)>", _SA_OU.FIXED_PREAMBLE)] == ["cstddef"]
    @test !occursin("extern \"C\"", _SA_OU.FIXED_PREAMBLE)
    @test occursin("fixed_facts<n, $(_SA_OU.FIXED_VERSION), ", _SA_OU.FIXED_PREAMBLE)
    @test !occursin("fixed_", _SA_OU.PREAMBLE) && !occursin("fixed_", _SA_OU.ARRAY_PREAMBLE)
    # A row is the first kind it is marked.
    @test _SA_OU.row_kind(merge(fix, Dict("array" => true))) === :array
    @test _SA_OU.row_kind(fix) === :fixed && !_SA_OU.states_fixed(arr) && _SA_OU.states_fixed(arrf)
end

# IR as clang writes it: each row's `own_facts`, and, for a row that asks,
# its `fixed_facts` and `fixed_leaf` (`codes` is `[levels, N…, size, align, kind]`).
function _sa_ir(dir, rows; version = _SA_OU.FIXED_VERSION)
    path = joinpath(dir, "own.ll")
    open(path, "w") do io
        for (id, size, fixed) in rows
            println(io, "define weak_odr dso_local void @_ZN16replibuild_force9own_factsILy$(id)ELy$(size)ELy8ELy14EEEvv() #0 comdat {\n  ret void\n}")
            if fixed !== nothing
                (codes, leaf) = fixed
                println(io, "define weak_odr dso_local void @_ZN16replibuild_force11fixed_factsILy$(id)ELy$(version)ENS_11fixed_codesIJ",
                        join(("Ly$(c)E" for c in codes)), "EEEEEvv() #0 comdat {\n  ret void\n}")
                println(io, "define weak_odr dso_local void @_ZN16replibuild_force10fixed_leafILy$(id)E$(leaf)EEvv() #0 comdat {\n  ret void\n}")
            end
            for k in ("end", "copy", "move", "arrmake", "arrdata")
                println(io, "define dso_local i32 @$(_SA_OU.helper(k, id))(ptr noundef %0) #1 {\n  ret i32 0\n}")
            end
        end
    end
    return path
end
const _SA_LEAVES = Dict("d" => "double", "N2sa2PtE" => "sa::Pt", "N2sa5arrayIdLj2EEE" => "sa::array<double, 2u>", "v" => "void")
_sa_demangle(sym) = (m = match(r"^_ZN16replibuild_force10fixed_leafILy(\d+)E(.+)EEvv$", sym);
                     m === nothing ? nothing : "void replibuild_force::fixed_leaf<$(m.captures[1])ull, $(_SA_LEAVES[m.captures[2]])>()")

@testset "the compiler's answer decides" begin
    mktempdir() do dir
        # 0: array<double, 2>. 1: array<array<double, 3>, 3>. 2: the library's
        # `array` that holds one more (no level). 3: a vector of array<double, 2>.
        # 4: a vector of the lookalike. 5: a row whose unit states nothing fixed.
        ir = _sa_ir(dir, [(0, 16, ([1, 2, 8, 8, 4], "d")),
                          (1, 72, ([2, 3, 3, 8, 8, 4], "d")),
                          (2, 24, ([0, 24, 8, 12], "N2sa5arrayIdLj2EEE")),
                          (3, 24, ([1, 2, 8, 8, 4], "d")),
                          (4, 24, ([0, 24, 8, 12], "N2sa5arrayIdLj2EEE")),
                          (5, 16, nothing)])
        facts = _SA_OU.fixed_facts(ir)
        @test facts[0] == (version = 1, codes = [1, 2, 8, 8, 4])
        @test facts[1].codes == [2, 3, 3, 8, 8, 4]
        @test facts[2].codes == [0, 24, 8, 12]
        @test !haskey(facts, 5)
        @test isempty(_SA_OU.fixed_facts(joinpath(dir, "absent.ll")))
        @test _SA_OU.fixed_leaves(ir; demangle = _sa_demangle) ==
              Dict(0 => "double", 1 => "double", 2 => "sa::array<double, 2u>", 3 => "double", 4 => "sa::array<double, 2u>")
        if RepliBuild.Compiler._demangle("_ZN16replibuild_force10fixed_leafILy1EN2sa2PtEEEvv") !== nothing
            @test _SA_OU.fixed_leaves(ir)[0] == "double"
        end
        @test _SA_OU.fixed_described([2, 3, 3, 8, 8, 4], "double") ==
              Dict{String,Any}("counts" => [3, 3], "elem" => Dict{String,Any}("size" => 8, "align" => 8, "kind" => 4, "type" => "double"))

        fixrow(id, key; kw...) = merge(Dict{String,Any}("id" => id, "key" => key, "expr" => "std::" * key, "from" => "parameter 1 of f$id",
                                                        "headers" => String["<array>"], "c_type" => key, "ret" => false,
                                                        "fixed" => true, "fixed_key" => key, "fixed_only" => true),
                                       Dict{String,Any}(String(k) => v for (k, v) in kw))
        arrrow(id, key) = Dict{String,Any}("id" => id, "key" => key, "expr" => "std::" * key, "from" => "parameter 1 of g$id",
                                           "headers" => String["<vector>"], "c_type" => key, "ret" => false, "array" => true,
                                           "array_key" => key, "array_only" => true, "leaf_fixed" => true)
        plan = Dict{String,Any}("rows" => Any[fixrow(0, _SA_A2; bytes = 16), fixrow(1, "array<std::array<double, 3UL>, 3UL>"),
                                              fixrow(2, "sa::array<double, 2U>"), arrrow(3, _SA_VA2), arrrow(4, _SA_LOOK),
                                              fixrow(5, "array<int, 9UL>")],
                                "skipped" => Any[])
        # The array rows' own facts, as the array block states them.
        open(ir, "a") do io
            for (id, leaf) in ((3, "St5arrayIdLm2EE"), (4, "N2sa5arrayIdLj2EEE"))
                println(io, "define weak_odr dso_local void @_ZN16replibuild_force9arr_factsILy$(id)ELy1ELy19ENS_9arr_codesIJLy1ELy$(id == 3 ? 16 : 24)ELy8ELy12EEEEEEvv() #0 comdat {\n  ret void\n}")
            end
        end
        _SA_OU.checked!(plan, ir; demangle = s -> occursin("fixed_leaf", s) ? _sa_demangle(s) : nothing)
        kept = Dict(r["key"] => r for r in plan["rows"])
        @test sort!(collect(keys(kept))) == sort([_SA_A2, "array<std::array<double, 3UL>, 3UL>", _SA_VA2, _SA_LOOK])
        @test kept[_SA_A2]["fixed_desc"]["counts"] == [2]
        @test kept["array<std::array<double, 3UL>, 3UL>"]["fixed_desc"]["counts"] == [3, 3]
        @test kept[_SA_VA2]["fixed_desc"]["elem"]["type"] == "double"
        # The lookalike's vector keeps its row: its leaf is just no fixed array.
        @test !haskey(kept[_SA_LOOK], "fixed_desc")
        why = Dict(s["key"] => s["reason"] for s in plan["skipped"])
        @test why["sa::array<double, 2U>"] == _SA_OU.NOT_FIXED && why["array<int, 9UL>"] == _SA_OU.NOT_FIXED
        @test sort!(String[n["key"] for n in plan["not_fixed_arrays"]]) == sort(["sa::array<double, 2U>", "array<int, 9UL>"])
        # A unit built under another convention says nothing this one reads.
        other = _sa_ir(mktempdir(), [(0, 16, ([1, 2, 8, 8, 4], "d"))]; version = _SA_OU.FIXED_VERSION + 1)
        stale = Dict{String,Any}("rows" => Any[fixrow(0, _SA_A2)], "skipped" => Any[])
        _SA_OU.checked!(stale, other; demangle = _sa_demangle)
        @test isempty(stale["rows"]) && stale["skipped"][1]["reason"] == _SA_OU.NOT_FIXED

        md = _SA_OU.metadata(plan, Dict{String,Any}(), Dict{String,Any}())
        f = md["fixed_arrays"]
        @test sort!(collect(keys(f))) == sort([_SA_A2, "array<std::array<double, 3UL>, 3UL>"])
        @test f[_SA_A2] == Dict{String,Any}("version" => 1, "size" => 16, "align" => 8, "from" => "parameter 1 of f0",
                                            "counts" => [2], "elem" => Dict{String,Any}("size" => 8, "align" => 8, "kind" => 4, "type" => "double"))
        # Written for their facts alone: not among the types held and ended.
        @test isempty(intersect(keys(md["types"]), keys(f)))
        # An array's leaf: a fixed array, or `false` where the build asked and
        # the compiler said no (old metadata has neither).
        @test md["arrays"][_SA_VA2]["leaf"]["fixed"]["counts"] == [2]
        @test md["arrays"][_SA_LOOK]["leaf"]["fixed"] === false
        @test String[n["key"] for n in md["not_fixed_arrays"]] == sort(["array<int, 9UL>", "sa::array<double, 2U>"])
        # With no fixed array, no such table: the metadata is what it was.
        empty_md = _SA_OU.metadata(Dict{String,Any}("rows" => Any[], "skipped" => Any[]), Dict{String,Any}(), Dict{String,Any}())
        @test !haskey(empty_md, "fixed_arrays") && !haskey(empty_md, "not_fixed_arrays")
    end
end

const _SA_FIX = Dict{String,Any}(
    _SA_A2 => Dict{String,Any}("version" => 1, "size" => 16, "align" => 8, "from" => "a row", "counts" => [2],
                               "elem" => Dict{String,Any}("size" => 8, "align" => 8, "kind" => 4, "type" => "double")),
    _SA_I4 => Dict{String,Any}("version" => 1, "size" => 16, "align" => 4, "from" => "a row", "counts" => [4],
                               "elem" => Dict{String,Any}("size" => 4, "align" => 4, "kind" => 2, "type" => "int")),
    _SA_I2 => Dict{String,Any}("version" => 1, "size" => 8, "align" => 4, "from" => "a row", "counts" => [2],
                               "elem" => Dict{String,Any}("size" => 4, "align" => 4, "kind" => 2, "type" => "int")),
    "array<double, 3UL>" => Dict{String,Any}("version" => 1, "size" => 24, "align" => 8, "from" => "a row", "counts" => [3],
                               "elem" => Dict{String,Any}("size" => 8, "align" => 8, "kind" => 4, "type" => "double")))

@testset "the Julia type of a fixed array" begin
    vs = n -> n in ("Pt", "array_double_2UL", "array_double_2U")
    t(counts, size, align, kind, type, whole) =
        _SA_W._fixed_julia_type(Dict{String,Any}("counts" => counts,
                                                 "elem" => Dict{String,Any}("size" => size, "align" => align, "kind" => kind, "type" => type)),
                                whole, _SA_STRUCTS, vs)
    @test t([2], 8, 8, 4, "double", 16) == ("NTuple{2, Cdouble}",)
    @test t([3, 3], 8, 8, 4, "double", 72) == ("NTuple{3, NTuple{3, Cdouble}}",)
    @test t([4], 1, 1, 1, "bool", 4) == ("NTuple{4, Bool}",)
    @test t([3], 1, 1, 9, "sa::Color", 3) == ("NTuple{3, UInt8}",)       # an enum is its integer
    @test t([4], 1, 1, 3, "unsigned char", 4) == ("NTuple{4, UInt8}",)
    @test t([2], 16, 8, 12, "sa::Pt", 32) == ("NTuple{2, Pt}",)
    @test t([2], 8, 8, 5, "int*", 16) == ("NTuple{2, Ptr{Cvoid}}",)
    # Not carried, with why.
    @test occursin("not 2 of", t([2], 8, 8, 4, "double", 24))
    @test occursin("which a Julia tuple has no element type for", t([2], 16, 16, 4, "long double", 32))
    @test occursin("no struct for its element type `sa::Hidden`", t([2], 8, 8, 12, "sa::Hidden", 16))
    @test t(Int[], 8, 8, 4, "double", 0) isa String
end

@testset "the element-name match" begin
    same = _SA_W._same_type_spelling
    @test same("std::array<double, 2ul>") == same("std::array<double, 2UL>") == "std::array<double,2ul>"
    @test same("A<B<int> >") == same("A<B<int>>")
    # The suffix's letters are kept: other template arguments.
    @test same("Foo<2u>") != same("Foo<2>")
    @test same("Foo<2u>") == same("Foo<2U>")
    # Only a literal: a name ending in digits and letters is a name.
    @test same("Vec3UL") == "Vec3UL"
    vs = n -> n in ("array_double_2UL", "array_double_2U")
    @test _SA_W._array_leaf_struct("std::array<double, 2ul>", 16, _SA_STRUCTS, vs) == ("array_double_2UL",)
    @test _SA_W._array_leaf_struct("sa::array<double, 2u>", 24, _SA_STRUCTS, vs) == ("array_double_2U",)
    # Matched as before (`fold = false`), it is not found, and the reason
    # says where it is and to build again.
    r = _SA_W._array_leaf_struct("sa::array<double, 2u>", 24, _SA_STRUCTS, vs; fold = false)
    @test r isa String && occursin("laid out as `array_double_2U`", r) && occursin("RepliBuild.build again", r)
    # With no struct at all, it does not say the debug information is missing
    # for a standard type: the build keeps such a layout only where crossed by value.
    r2 = _SA_W._array_leaf_struct("std::array<double, 7ul>", 56, _SA_STRUCTS, vs)
    @test occursin("only where a function takes or returns one by value", r2)
    @test occursin("spells the name another way", _SA_W._array_leaf_struct("sa::Other<int const*>", 8, _SA_STRUCTS, vs))
end

# The metadata's entry for an array, as the build writes it.
function _sa_entry(id; leaf)
    return Dict{String,Any}(
        "version" => 1, "size" => 24, "align" => 8, "ends" => true, "copy" => true, "move" => true,
        "end_symbol" => "replibuild_own_end_$id", "copy_symbol" => "replibuild_own_copy_$id",
        "move_symbol" => "replibuild_own_move_$id", "make_symbol" => "replibuild_own_arrmake_$id",
        "data_symbol" => "replibuild_own_arrdata_$id", "builds" => true, "view" => false, "text" => false,
        "plain" => true, "writes" => false, "depth" => 1, "strides" => Int[], "leaf" => leaf, "from" => "a row")
end
_sa_leaf(type, size; fixed = missing) = (d = Dict{String,Any}("size" => size, "align" => 8, "kind" => 12, "type" => type);
                                         fixed === missing || (d["fixed"] = fixed); d)

@testset "the wrapper's plan for a vector of fixed arrays" begin
    vs = n -> n in ("Pt", "array_double_2UL", "array_double_2U")
    plan(key, entry) = _SA_W._array_plan("const $key&", Dict{String,Any}(key => entry), _SA_STRUCTS; value_struct = vs)
    two = Dict{String,Any}("counts" => [2], "elem" => Dict{String,Any}("size" => 8, "align" => 8, "kind" => 4, "type" => "double"))
    p = plan(_SA_VA2, _sa_entry(3; leaf = _sa_leaf("std::array<double, 2ul>", 16; fixed = two)))
    @test (p.jtype, p.vector, p.elem, p.leaf_size) == ("Vector{NTuple{2, Cdouble}}", "AbstractVector{NTuple{2, Cdouble}}", "NTuple{2, Cdouble}", 16)
    # The leaf asked about and said no: its struct, found by the debug
    # information's spelling.
    q = plan(_SA_LOOK, _sa_entry(4; leaf = _sa_leaf("sa::array<double, 2u>", 24; fixed = false)))
    @test q.jtype == "Vector{array_double_2U}"
    # Metadata from before fixed arrays: as it was, refused, with the reason.
    r1 = plan(_SA_VA2, _sa_entry(3; leaf = _sa_leaf("std::array<double, 2ul>", 16)))
    @test r1 isa String && occursin("laid out as `array_double_2UL`", r1) && occursin("RepliBuild.build again", r1)
    r2 = plan(_SA_LOOK, _sa_entry(4; leaf = _sa_leaf("sa::array<double, 2u>", 24)))
    @test r2 isa String && occursin("RepliBuild.build again", r2)
    # A described fixed array the wrapper does not carry says why.
    bad = Dict{String,Any}("counts" => [2], "elem" => Dict{String,Any}("size" => 8, "align" => 8, "kind" => 12, "type" => "sa::Hidden"))
    r = plan(_SA_VA2, _sa_entry(3; leaf = _sa_leaf("std::array<sa::Hidden, 2ul>", 16; fixed = bad)))
    @test r isa String && occursin("its elements (`std::array<sa::Hidden, 2ul>`) are fixed arrays", r)
end

@testset "the wrapper's plan for a position" begin
    vs = n -> n == "Pt"
    p = _SA_W._fixed_type_plan(_SA_I4, _SA_FIX, _SA_STRUCTS; value_struct = vs)
    @test p == (key = _SA_I4, jtype = "NTuple{4, Int32}", count = 4)
    @test _SA_W._fixed_type_plan("array<int, 9UL>", _SA_FIX, _SA_STRUCTS) === nothing
    stale = Dict{String,Any}(_SA_I4 => merge(_SA_FIX[_SA_I4], Dict{String,Any}("version" => 99)))
    @test occursin("Run RepliBuild.build again", _SA_W._fixed_type_plan(_SA_I4, stale, _SA_STRUCTS))
    # The signature: what it took, a tuple of as many, or a Ref of one;
    # exactly the element type where an overload set has another such tuple.
    @test _SA_W._fixed_param_spelling("Ref{array_int_4UL}", p, false) ==
          "Union{NTuple{4, Any}, Base.RefValue{<:NTuple{4, Any}}, Ref{array_int_4UL}}"
    @test _SA_W._fixed_param_spelling("Ref{array_int_4UL}", p, true) ==
          "Union{NTuple{4, Int32}, Base.RefValue{NTuple{4, Int32}}, Ref{array_int_4UL}}"
    @test _SA_W._fixed_param_spelling("Any", p, false) == "Any"
    # Overloads that take a tuple of as many elements of another type.
    at(c) = (k = _SA_FG.fixed_array_key(c); x = k === nothing ? nothing : _SA_W._fixed_type_plan(k, _SA_FIX, _SA_STRUCTS);
             x isa NamedTuple ? (x.count, x.jtype) : nothing)
    pos = _SA_W._fixed_overload_positions(_SA_FNS, at)
    @test pos == Dict("_ZN2sa4pickERKSt5arrayIiLm2EE" => Set([1]), "_ZN2sa4pickERKSt5arrayIdLm2EE" => Set([1]))
end

@enum _SAColor::UInt8 _SARed = 1 _SAGreen = 2

const _SA_LIB = abspath(first(filter(p -> occursin("libjulia", basename(p)), Base.Libc.Libdl.dllist())))

function _sa_gen(meta)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "sa"
    root = "$(escape_string(dir))"
    [link]
    enable_lto = false
    [wrap]
    language = "cpp"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    res = redirect_stdout(devnull) do
        Base.invokelatest(_SA_W.generate_introspective_module_cpp, cfg, _SA_LIB, meta, "Sa", _SA_W.create_type_registry(cfg), true)
    end
    return res isa Tuple ? String(first(res)) : String(res)
end

@testset "the wrapper: the signature, the body, what was there" begin
    two = Dict{String,Any}("counts" => [2], "elem" => Dict{String,Any}("size" => 8, "align" => 8, "kind" => 4, "type" => "double"))
    arrays = Dict{String,Any}(_SA_VA2 => _sa_entry(3; leaf = _sa_leaf("std::array<double, 2ul>", 16; fixed = two)),
                              _SA_LOOK => _sa_entry(4; leaf = _sa_leaf("sa::array<double, 2u>", 24; fixed = false)))
    own(fixed, arrays) = merge(Dict{String,Any}("types" => Dict{String,Any}(), "skipped" => Any[], "arrays" => arrays),
                               fixed === nothing ? Dict{String,Any}() : Dict{String,Any}("fixed_arrays" => fixed))
    meta(o) = Dict{String,Any}("functions" => deepcopy(_SA_FNS), "globals" => Dict{String,Any}(),
                               "struct_definitions" => deepcopy(_SA_STRUCTS), "record_abi" => deepcopy(_SA_ABI), "ownership" => o)
    code = _sa_gen(meta(own(_SA_FIX, arrays)))
    ex = Meta.parseall(code)
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)
    sig(name) = sort!([String(m.captures[1]) for m in eachmatch(Regex("\nfunction " * name * "\\(([^\n]*)\\)(?:::[^\n]+)?\n"), code)])
    body(name) = (m = match(Regex("\nfunction " * name * "\\([^\n]*\n(.*?)\nend\n", "s"), code);
                  m === nothing ? "no function $name" : String(m.captures[1]))

    @test sig("sum2") == ["a::Union{NTuple{2, Any}, Base.RefValue{<:NTuple{2, Any}}, array_double_2UL}"]
    @test occursin("_rb_x1 = RepliBuild.CxxArrays.fixed_value(NTuple{2, Cdouble}, a)", body("sum2"))
    @test sig("isum4") == ["a::Union{NTuple{4, Any}, Base.RefValue{<:NTuple{4, Any}}, Ref{array_int_4UL}}"]
    @test occursin("RepliBuild.CxxArrays.fixed_arg(NTuple{4, Int32}, Ptr{array_int_4UL}, a)", body("isum4"))
    @test occursin("RepliBuild.CxxArrays.fixed_out(NTuple{4, Int32}, Ptr{array_int_4UL}, a)", body("fill4"))
    # Told apart by the tuple's element type.
    @test sig("pick") == ["arg0::Union{NTuple{2, Cdouble}, Base.RefValue{NTuple{2, Cdouble}}, Ref{array_double_2UL}}",
                          "arg0::Union{NTuple{2, Int32}, Base.RefValue{NTuple{2, Int32}}, Ref{array_int_2UL}}"]
    # A vector of them is a vector of tuples; the library's own `array` keeps its struct.
    @test occursin("array_arg(Vector{NTuple{2, Cdouble}}, ", body("vsum"))
    @test occursin("array_arg(Vector{array_double_2U}, ", body("lookalike"))
    # Returned, it is its tuple: by value the bytes of the struct the call
    # returns, by `const&` a copy read from the address. What it returned
    # before is `<name>_struct` and `<name>_ptr`.
    @test occursin("\nfunction origin()::NTuple{2, Cdouble}\n", code)
    @test occursin("return Base.reinterpret(NTuple{2, Cdouble}, RepliBuild.JITManager.invoke(", body("origin"))
    @test occursin(", array_double_2UL))", body("origin"))
    @test occursin("\nfunction origin_struct()\n", code) && occursin(", array_double_2UL)", body("origin_struct"))
    @test !occursin("reinterpret", body("origin_struct"))
    @test occursin("\nfunction basis(i::Integer)::NTuple{3, Cdouble}\n", code)
    @test occursin("return Base.unsafe_load(Ptr{NTuple{3, Cdouble}}(ptr))", body("basis"))
    @test occursin("ptr == C_NULL && Base.error(", body("basis"))
    @test occursin("\nfunction basis_ptr(i::Integer)\n", code) && occursin("Ptr{array_double_3UL}, Cint(i))", body("basis_ptr"))
    @test occursin("origin_struct", match(r"\nexport ([^\n]*)", code).captures[1])
    @test occursin("basis_ptr", match(r"\nexport ([^\n]*)", code).captures[1])
    @test occursin("\nBase.convert(::Type{NTuple{2, Cdouble}}, x::array_double_2UL) = Base.reinterpret(NTuple{2, Cdouble}, x)\n", code)
    # One conversion each way per struct, none for a struct no fixed array is.
    @test count("Base.convert(::Type{NTuple", code) == 2
    @test occursin("\nBase.convert(::Type{array_double_2UL}, x::NTuple{2, Cdouble}) = Base.reinterpret(array_double_2UL, x)\n", code)
    @test count(r"\nBase\.convert\(::Type\{array_", code) == 2

    # A `Vector` of the struct, at a parameter the function rewrites, takes
    # back what it wrote: `CxxArrays._write_back!` reads the result as tuples
    # and converts it to the vector's own type.
    conv_module(chunk) = (mod = Module(:SAConv);
                          Core.eval(mod, :(const RepliBuild = $RepliBuild));
                          Core.eval(mod, :(struct array_double_2UL; _M_elems::NTuple{2, Cdouble}; end));
                          Base.include_string(mod, chunk); mod)
    struct_text = "\nstruct array_double_2UL\n"
    vs = n -> n == "array_double_2UL"
    @testset "a vector of the struct takes back what the function wrote" begin
        mod = conv_module(_SA_W._fixed_convert_chunk(struct_text, _SA_STRUCTS, _SA_FIX, vs))
        S = mod.array_double_2UL
        v = [S((1.0, 2.0))]
        @test convert(typeof(v), NTuple{2, Cdouble}[(3.0, 5.0), (2.0, -2.0)]) == [S((3.0, 5.0)), S((2.0, -2.0))]
        @test convert(NTuple{2, Cdouble}, S((1.5, 2.5))) === (1.5, 2.5)
    end

    @testset "with no answer from the compiler, the wrapper is what it was" begin
        old_arrays = Dict{String,Any}(_SA_VA2 => _sa_entry(3; leaf = _sa_leaf("std::array<double, 2ul>", 16)),
                                      _SA_LOOK => _sa_entry(4; leaf = _sa_leaf("sa::array<double, 2u>", 24)))
        old = _sa_gen(meta(own(nothing, old_arrays)))
        @test !occursin("fixed_value", old) && !occursin("fixed_arg", old) && !occursin("fixed_out", old)
        @test !occursin("NTuple{2, Any}", old) && !occursin("Base.convert(::Type{NTuple", old)
        @test occursin("\nfunction sum2(a::array_double_2UL)\n", old)
        @test occursin("\nfunction isum4(a::Ref{array_int_4UL})\n", old)
        # The vectors refused as before: their parameter is the pointer it was.
        @test !occursin("array_arg", old)
        # Only the functions with a fixed array, or a vector of one, differ.
        methods_of(text) = (d = Dict{String,Set{String}}();
                            for m in eachmatch(r"\nfunction (\w+)\([^\n]*\n.*?\nend\n"s, text)
                                push!(get!(() -> Set{String}(), d, String(m.captures[1])), String(m.match))
                            end; d)
        changed = (da = methods_of(code); db = methods_of(old);
                   Set(n for n in union(keys(da), keys(db)) if n != "dispatch_tier" && get(da, n, nothing) != get(db, n, nothing)))
        @test changed == Set(["sum2", "isum4", "fill4", "pick", "vsum", "lookalike", "origin", "origin_struct",
                              "basis", "basis_ptr"])
        @test occursin("\nfunction origin()\n", old) && !occursin("origin_struct", old) && !occursin("basis_ptr", old)
    end

    @testset "a sibling the library names already is not written" begin
        taken = Dict{String,Any}("functions" => vcat(deepcopy(_SA_FNS),
                                     Any[_sa_fn("_ZN2sa13origin_structEv", "sa::origin_struct()", "int",
                                                Tuple{String,String,String}[]; name = "origin_struct")]),
                                 "globals" => Dict{String,Any}(), "struct_definitions" => deepcopy(_SA_STRUCTS),
                                 "record_abi" => deepcopy(_SA_ABI), "ownership" => own(_SA_FIX, arrays))
        t = _sa_gen(taken)
        @test count("\nfunction origin_struct(", t) == 1
        b = match(r"\nfunction origin\(\)[^\n]*\n(.*?)\nend\n"s, t).captures[1]
        @test occursin("is not offered as `origin_struct`: the library has a function of that name", b)
    end

    @testset "negative check: the plan neutered is the old wrapper" begin
        src = read(joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", "GeneratorCpp.jl"), String)
        @eval _SA_W _fixed_type_plan(key::AbstractString, own_fixed, structs; value_struct = _ -> false) = nothing
        try
            neutered = _sa_gen(meta(own(_SA_FIX, arrays)))
            @test !occursin("fixed_value", neutered) && !occursin("fixed_arg", neutered)
            @test occursin("\nfunction sum2(a::array_double_2UL)\n", neutered)
        finally
            m = match(r"\nfunction _fixed_type_plan\(.*?\n    return \(key = String\(key\), jtype = found\[1\], count = [^\n]*\)\nend\n"s, src)
            Base.include_string(_SA_W, String(m.match))
        end
        @test Base.invokelatest(_SA_W._fixed_type_plan, _SA_I4, _SA_FIX, _SA_STRUCTS) isa NamedTuple
    end

    @testset "negative check: without the overload rule, a tuple reaches both" begin
        src = read(joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", "GeneratorCpp.jl"), String)
        @eval _SA_W _fixed_overload_positions(functions, fixed_at) = Dict{String,Set{Int}}()
        try
            loose = _sa_gen(meta(own(_SA_FIX, arrays)))
            picks = [String(m.captures[1]) for m in eachmatch(r"\nfunction pick\(([^\n]*)\)\n", loose)]
            @test count(s -> occursin("NTuple{2, Any}", s), picks) == 2
        finally
            m = match(r"\nfunction _fixed_overload_positions\(.*?\n    return out\nend\n"s, src)
            Base.include_string(_SA_W, String(m.match))
        end
        @test !isempty(Base.invokelatest(_SA_W._fixed_overload_positions, _SA_FNS,
                                         c -> (k = _SA_FG.fixed_array_key(c); k === nothing ? nothing : (2, k))))
    end

    @testset "negative check: without the conversion back, the write-back fails" begin
        src = read(joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", "GeneratorCpp.jl"), String)
        # The chunk as it was before the conversion back: the struct to the tuple alone.
        @eval _SA_W _fixed_convert_chunk(text::AbstractString, structs, own_fixed, value_struct) =
            "Base.convert(::Type{NTuple{2, Cdouble}}, x::array_double_2UL) = Base.reinterpret(NTuple{2, Cdouble}, x)\n"
        try
            mod = conv_module(Base.invokelatest(_SA_W._fixed_convert_chunk, struct_text, _SA_STRUCTS, _SA_FIX, vs))
            S = mod.array_double_2UL
            @test_throws MethodError convert(Vector{S}, NTuple{2, Cdouble}[(3.0, 5.0)])
        finally
            m = match(r"\nfunction _fixed_convert_chunk\(.*?\nend\n"s, src)
            Base.include_string(_SA_W, String(m.match))
        end
        mod = conv_module(Base.invokelatest(_SA_W._fixed_convert_chunk, struct_text, _SA_STRUCTS, _SA_FIX, vs))
        @test convert(Vector{mod.array_double_2UL}, NTuple{2, Cdouble}[(3.0, 5.0)]) == [mod.array_double_2UL((3.0, 5.0))]
    end

    @testset "negative check: without the suffix fold, the lookalike is refused" begin
        src = read(joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", "GeneratorCpp.jl"), String)
        @eval _SA_W _same_type_spelling(t::AbstractString) = replace(String(t), r"\s+" => "")
        try
            unfolded = _sa_gen(meta(own(_SA_FIX, arrays)))
            @test !occursin("array_arg(Vector{array_double_2U}, ", unfolded)
        finally
            m = match(r"\n_same_type_spelling\(t::AbstractString\) =\n[^\n]*\n"s, src)
            Base.include_string(_SA_W, String(m.match))
        end
        @test Base.invokelatest(_SA_W._same_type_spelling, "x<2UL>") == "x<2ul>"
    end
end

@testset "the runtime" begin
    T2 = NTuple{2, Cdouble}
    @testset "a tuple as the fixed array's type" begin
        @test _SA_CA.fixed_tuple(T2, (1, 2)) === (1.0, 2.0)
        @test _SA_CA.fixed_tuple(NTuple{2, NTuple{2, Int32}}, ((1, 2), (3, 4))) === (Int32.((1, 2)), Int32.((3, 4)))
        @test_throws ArgumentError _SA_CA.fixed_tuple(T2, (1.0, 2.0, 3.0))
        @test_throws InexactError _SA_CA.fixed_tuple(NTuple{2, UInt8}, (1, 256))
        # An enumerator is its integer, as an array's element.
        @test _SA_CA.fixed_tuple(NTuple{2, UInt8}, (_SARed, _SAGreen)) === (0x01, 0x02)
        # ...and an element of a vector: a tuple converted the same way.
        @test _SA_CA._element(T2, (1, 2)) === (1.0, 2.0)
        @test _SA_CA._converted(T2, [(1, 2), (3, 4)]) == T2[(1, 2), (3, 4)]
    end
    @testset "by value" begin
        @test _SA_CA.fixed_value(T2, (1, 2)) === (1.0, 2.0)
        @test _SA_CA.fixed_value(T2, Ref((1, 2))) === (1.0, 2.0)
        s = (a = 1,)
        @test _SA_CA.fixed_value(T2, s) === s          # anything else, as it came
    end
    @testset "by reference" begin
        a = _SA_CA.fixed_arg(T2, Ptr{Cvoid}, (1, 2))
        @test a isa RepliBuild.JITManager.PointerArg && GC.@preserve(a, unsafe_load(Ptr{T2}(a.ptr))) === (1.0, 2.0)
        r = Ref{T2}((3.0, 4.0))
        b = _SA_CA.fixed_arg(T2, Ptr{Cvoid}, r)
        @test b.ptr == Base.unsafe_convert(Ptr{Cvoid}, r) && b.keep === r
        c = _SA_CA.fixed_arg(T2, Ptr{Cvoid}, Ref((5, 6)))   # converted: a copy
        @test c.ptr != C_NULL && GC.@preserve(c, unsafe_load(Ptr{T2}(c.ptr))) === (5.0, 6.0)
        p = Ptr{Cvoid}(UInt(0x1000))
        @test _SA_CA.fixed_arg(T2, Ptr{Cvoid}, p).ptr == p
    end
    @testset "written through" begin
        r = Ref{T2}((0.0, 0.0))
        o = _SA_CA.fixed_out(T2, Ptr{Cvoid}, r)
        @test o.ptr == Base.unsafe_convert(Ptr{Cvoid}, r)
        unsafe_store!(Ptr{T2}(o.ptr), (7.0, 8.0))
        @test r[] === (7.0, 8.0)
        e = try _SA_CA.fixed_out(T2, Ptr{Cvoid}, (1.0, 2.0)); nothing catch x; x end
        @test e isa ArgumentError && occursin("Ref{Tuple{Float64, Float64}}", sprint(showerror, e))
        @test_throws ArgumentError _SA_CA.fixed_out(T2, Ptr{Cvoid}, Ref((1, 2)))
    end
    @testset "a vector of tuples is passed where it is" begin
        v = [(1.0, 2.0), (3.0, 4.0)]
        keep = Any[]
        (p, n) = _SA_CA._lower!(keep, Vector{T2}, v)
        @test p == Ptr{Cvoid}(pointer(v)) && n == 2 && keep[1] === v
        keep2 = Any[]
        (_, n2) = _SA_CA._lower!(keep2, Vector{T2}, [(1, 2)])
        @test n2 == 1 && keep2[1] == T2[(1.0, 2.0)]
    end
end
