# test/test_vectors.jl — a Julia vector where C++ takes or returns an array
# (2026-12-07). Toolchain-free: metadata and IR shaped like what clang 23 writes.
#
# One rule, in four places:
#
#   * A type that MAY be an array (a `std::vector`) is nominated by
#     `FunctionGen.array_key`, by its name alone.
#   * The build puts it to its compiler (`OwnershipUnit`: an `array` row,
#     `ARRAY_PREAMBLE`, `arr_facts`, `arr_leaves`). Only a type the compiler
#     says is a contiguous array is in the metadata's `ownership.arrays`, with
#     what it holds; `std::vector<bool>` is refused by those facts, never by
#     its name.
#   * GeneratorCpp acts on that entry (`_array_plan`): a parameter by value,
#     by `const&` or by `&&` takes a Julia vector, a return by value or by
#     `const&` is one, and a reference that is not `const` takes a `Vector`
#     the function's result is written back into. Where another overload
#     takes a Julia vector of the same elements at the position as something
#     else, the array takes none there (`_array_overload_positions`); an
#     overload that reads a vector is not wrapped beside its twin that writes
#     it (`_array_const_shadowed`).
#   * `RepliBuild.CxxArrays` is what the wrapper calls: the elements are
#     copied each way by the two functions the build compiled for the type.
#
# The live calls are devtests' test_vectors_live.jl.

using Test
using RepliBuild

const _VC_FG = RepliBuild.JLCSIRGenerator.FunctionGen
const _VC_OU = RepliBuild.OwnershipUnit
const _VC_CA = RepliBuild.CxxArrays
const _VC_CO = RepliBuild.CxxObjects
const _VC_W = RepliBuild.Wrapper

_vc_vec(elem) = "vector<$elem, std::allocator<$elem> >"
const _VC_INT = _vc_vec("int")
const _VC_DBL = _vc_vec("double")
const _VC_PT = _vc_vec("vec::Pt")
const _VC_PTS = _vc_vec("std::" * _VC_PT)
const _VC_BOOL = _vc_vec("bool")
const _VC_STRING = "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >"
const _VC_STRS = _vc_vec(_VC_STRING)

@testset "which types may be an array" begin
    key = _VC_FG.array_key
    pos = _VC_FG.array_position
    @testset "a vector, by value or by one reference" begin
        @test key(_VC_INT) == _VC_INT
        @test key("const $_VC_INT&") == _VC_INT
        @test key("$_VC_INT const&") == _VC_INT
        @test key("$_VC_INT&&") == _VC_INT
        @test key("$_VC_INT&") == _VC_INT
        @test key("const $_VC_INT") == _VC_INT
        # Spelled with its scope, as a demangled name spells it: the same
        # spelling `owned_key` files a by-value one under.
        @test key("std::$_VC_INT") == "std::$_VC_INT"
        @test key("const std::$_VC_INT&") == "std::$_VC_INT"
        # A `*` inside the arguments is the element's, not the type's.
        @test key("const $(_vc_vec("const vec::Pt *"))&") == _vc_vec("const vec::Pt *")
        @test key(_VC_PTS) == _VC_PTS
        # The name only nominates: `std::vector<bool>` and a library's own
        # `vector` are asked about like any other.
        @test key("const $_VC_BOOL&") == _VC_BOOL
        @test key("const vector<int>&") == "vector<int>"
    end
    @testset "what is none" begin
        for c in ("const $_VC_INT*", "$_VC_INT*", "$_VC_INT[2]", "$_VC_INT**", "$_VC_INT*&", "int", "void", "",
                  "const int*", "deque<int, std::allocator<int> >", "const $_VC_STRING&",
                  "span<const int, 18446744073709551615UL>", "initializer_list<int>", "myvector<int>",
                  "function<void (const $_VC_INT &)>", "pair<$_VC_INT, int>")
            @test (c, key(c)) == (c, nothing)
        end
    end
    @testset "how a position takes it" begin
        @test pos(_VC_INT) === :value
        @test pos("const $_VC_INT") === :value
        @test pos("const $_VC_INT&") === :const_ref
        @test pos("$_VC_INT const&") === :const_ref
        @test pos("$_VC_INT&&") === :rvalue_ref
        @test pos("$_VC_INT&") === :ref
    end
end

# A function row as the build writes one.
function _vc_fn(mangled, demangled, ret, params; name = "f", class = "vec", method = false)
    jret = ret == "int" ? "Cint" : ret == "long" ? "Clong" : ret == "void" ? "Cvoid" :
           endswith(ret, "&") || endswith(ret, "*") ? "Ptr{Cvoid}" : ret
    return Dict{String,Any}(
        "name" => name, "mangled" => mangled, "demangled" => demangled, "class" => class,
        "is_method" => method, "is_vararg" => false, "is_noexcept" => false, "has_object_pointer" => method,
        "parameters_source" => "dwarf", "return_type_source" => "dwarf",
        "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j, "position" => i - 1)
                            for (i, (n, c, j)) in enumerate(params)],
        "return_type" => Dict{String,Any}("c_type" => ret, "julia_type" => jret))
end

const _VC_STRUCTS = Dict{String,Any}(
    "Pt" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x10", "scope" => "vec", "scopes" => Any["vec"],
                             "members" => Any[Dict{String,Any}("name" => "x", "c_type" => "long", "julia_type" => "Clong", "offset" => "0x0", "size" => 8),
                                              Dict{String,Any}("name" => "y", "c_type" => "long", "julia_type" => "Clong", "offset" => "0x8", "size" => 8)]),
    "Poly" => Dict{String,Any}("kind" => "class", "byte_size" => "0x18", "scope" => "vec", "scopes" => Any["vec"],
                               "members" => Any[Dict{String,Any}("name" => "pts_", "c_type" => _VC_PT, "julia_type" => "Any", "offset" => "0x0", "size" => 24)]))
_vc_abi(keys...) = Dict{String,Any}(k => Dict{String,Any}("byte_size" => k == _VC_BOOL ? "0x28" : "0x18",
                                                          "pass" => "reference", "scope" => "std") for k in keys)
const _VC_ABI = _vc_abi(_VC_INT, _VC_DBL, _VC_PT, _VC_PTS, _VC_BOOL)

const _VC_FNS = Any[
    _vc_fn("_ZN3vec3sumERKSt6vectorIiSaIiEE", "vec::sum(std::vector<int, std::allocator<int> > const&)", "long",
           [("v", "const $_VC_INT&", "Ref{$_VC_INT}")]; name = "sum"),
    _vc_fn("_ZN3vec9sum_valueESt6vectorIiSaIiEE", "vec::sum_value(std::vector<int, std::allocator<int> >)", "long",
           [("v", _VC_INT, _VC_INT)]; name = "sum_value"),
    _vc_fn("_ZN3vec9sum_movedEOSt6vectorIiSaIiEE", "vec::sum_moved(std::vector<int, std::allocator<int> >&&)", "long",
           [("v", "$_VC_INT&&", "Ref{$_VC_INT}")]; name = "sum_moved"),
    _vc_fn("_ZN3vec6appendERSt6vectorIiSaIiEEi", "vec::append(std::vector<int, std::allocator<int> >&, int)", "void",
           [("v", "$_VC_INT&", "Ref{$_VC_INT}"), ("x", "int", "Cint")]; name = "append"),
    _vc_fn("_ZN3vec4iotaEi", "vec::iota(int)", _VC_INT, [("n", "int", "Cint")]; name = "iota"),
    _vc_fn("_ZN3vec4meanERKSt6vectorIdSaIdEE", "vec::mean(std::vector<double, std::allocator<double> > const&)", "int",
           [("v", "const $_VC_DBL&", "Ref{$_VC_DBL}")]; name = "mean"),
    _vc_fn("_ZNK3vec4Poly6pointsEv", "vec::Poly::points() const", "const $_VC_PT&",
           [("this", "const Poly*", "Ptr{Poly}")]; name = "points", class = "vec::Poly", method = true),
    _vc_fn("_ZN3vec4Poly15points_writableEv", "vec::Poly::points_writable()", "$_VC_PT&",
           [("this", "Poly*", "Ptr{Poly}")]; name = "points_writable", class = "vec::Poly", method = true),
    _vc_fn("_ZN3vec12count_pointsERKSt6vectorIS0_INS_2PtESaIS1_EESaIS3_EE",
           "vec::count_points(std::vector<std::vector<vec::Pt, std::allocator<vec::Pt> >, std::allocator<std::vector<vec::Pt, std::allocator<vec::Pt> > > > const&)",
           "long", [("paths", "const $_VC_PTS&", "Ref{$_VC_PTS}")]; name = "count_points"),
    _vc_fn("_ZN3vec10count_trueERKSt6vectorIbSaIbEE", "vec::count_true(std::vector<bool, std::allocator<bool> > const&)", "long",
           [("v", "const $_VC_BOOL&", "Ref{$_VC_BOOL}")]; name = "count_true")]

@testset "the plan: one row per type that may be an array" begin
    plan = _VC_OU.plan(_VC_FNS, _VC_STRUCTS, _VC_ABI)
    cands = plan["candidates"]
    keys_ = sort!(unique(String[c["key"] for c in cands]))
    @test keys_ == sort([_VC_INT, _VC_DBL, _VC_PT, _VC_PTS, _VC_BOOL])
    @test all(c -> get(c, "array", false) == true && c["array_key"] == c["key"], cands)
    @test all(c -> _VC_OU.row_kind(c) === :array, cands)
    # (`Poly` has a `std::vector<Pt>` member, which adds the function that assigns one.)
    @test all(c -> _VC_OU.row_helpers(c) == ("end", "copy", "move", "arrmake", "arrdata", (c["key"] == _VC_PT ? ("setobj",) : ())...), cands)
    # A type something crosses by value has a row for more than its two
    # functions; one taken by reference alone has it for those alone.
    only_ = Dict(k => all(c -> get(c, "array_only", false) == true, [c for c in cands if c["key"] == k]) for k in keys_)
    @test only_ == Dict(_VC_INT => false, _VC_DBL => true, _VC_PT => true, _VC_PTS => true, _VC_BOOL => true)
    exprs(k) = String[c["expr"] for c in cands if c["key"] == k]
    # Named by the function that returns it, by a parameter's spelling with
    # its reference left on (the row cuts it: `const&`, `&` and `&&` are one
    # type, and the best few lines are kept), and by its own name.
    @test exprs(_VC_INT) == ["decltype(replibuild_force::own_args<int>::m(&vec::iota))",
                             "std::vector<int, std::allocator<int> > const&",
                             "std::vector<int, std::allocator<int> >&", "std::$_VC_INT"]
    @test "std::vector<double, std::allocator<double> > const&" in exprs(_VC_DBL)
    @test "std::$_VC_DBL" in exprs(_VC_DBL)
    @test any(e -> occursin("mc(&vec::Poly::points)", e), exprs(_VC_PT))
    # A line that writes a standard container includes its header, and not
    # <memory> for the allocator the name spells.
    for c in cands
        startswith(c["expr"], "std::") || continue
        @test "<vector>" in c["headers"]
        @test !("<memory>" in c["headers"])
    end
    # ...which a line that names what only <memory> declares keeps.
    shared = _vc_vec("std::shared_ptr<int>")
    p2 = _VC_OU.plan(Any[_vc_fn("_ZN3vec1gERKSt6vectorISt10shared_ptrIiESaIS2_EE",
                                "vec::g(std::vector<std::shared_ptr<int>, std::allocator<std::shared_ptr<int> > > const&)", "int",
                                [("v", "const $shared&", "Ref{$shared}")]; name = "g")],
                     Dict{String,Any}(), Dict{String,Any}())
    @test all(c -> "<memory>" in c["headers"] && "<vector>" in c["headers"], p2["candidates"])
    # An out-parameter alone nominates its type, for the two functions
    # alone (it is built from the caller's elements and read back); so does a
    # pointer nothing else names it beside, for its maker (test_pointed_containers.jl).
    p3 = _VC_OU.plan(Any[_VC_FNS[4]], Dict{String,Any}(), Dict{String,Any}())
    @test unique(String[c["key"] for c in p3["candidates"]]) == [_VC_INT]
    @test all(c -> get(c, "array", false) == true && get(c, "array_only", false) == true, p3["candidates"])
    @test String[c["expr"] for c in p3["candidates"]] ==
          ["std::vector<int, std::allocator<int> >&", "std::$_VC_INT"]
    p3b = _VC_OU.plan(Any[_vc_fn("_ZN3vec1hEPKSt6vectorIiSaIiEE", "vec::h(std::vector<int, std::allocator<int> > const*)", "int",
                                 [("v", "const $_VC_INT*", "Ptr{Cvoid}")]; name = "h")],
                      Dict{String,Any}(), Dict{String,Any}())
    @test unique(String[c["key"] for c in p3b["candidates"]]) == [_VC_INT] && isempty(p3b["skipped"])
    @test all(c -> get(c, "array_only", false) == true, p3b["candidates"])
    # A reference that is not const is the library's own, which `RepliBuild.elements`
    # reads where it is: the type is asked about, once for its member too.
    p4 = _VC_OU.plan(Any[_VC_FNS[8]], _VC_STRUCTS, _VC_ABI)
    @test unique(c["key"] for c in p4["candidates"]) == [_VC_PT]
    # With no vector anywhere the plan is what it was: no row is marked.
    p5 = _VC_OU.plan(Any[_vc_fn("_ZN3vec1kEi", "vec::k(int)", "int", [("n", "int", "Cint")]; name = "k")],
                     Dict{String,Any}(), Dict{String,Any}())
    @test isempty(p5["candidates"])
end

@testset "the unit: an array row and its block, only where there is one" begin
    plain = Dict{String,Any}("id" => 0, "key" => "Box", "expr" => "vec::Box", "from" => "its own name", "headers" => String[])
    arr = Dict{String,Any}("id" => 1, "key" => _VC_INT, "expr" => "std::$_VC_INT const&", "from" => "parameter 1 of f",
                           "headers" => String["<vector>"], "array" => true, "array_key" => _VC_INT)
    with = _VC_OU.unit_text(["<vector>"], Any[plain, arr])
    without = _VC_OU.unit_text(["<vector>"], Any[plain])
    @test occursin(_VC_OU.ARRAY_PREAMBLE, with)
    @test occursin("\nRB_OWN_ARRAY_ROW(1, std::$_VC_INT const&)   // parameter 1 of f\n", with)
    @test occursin("\nRB_OWN_ROW(0, vec::Box)   // its own name\n", with)
    # A unit with no array row is the text it was: no line of the block.
    @test !occursin("arr_", without) && !occursin("ARRAY", without)
    @test without == replace(with, _VC_OU.ARRAY_PREAMBLE * "\n" => "", r"RB_OWN_ARRAY_ROW\(1,[^\n]*\n" => "")
    # Every row is one line, found by its number.
    @test sort!(collect(values(_VC_OU.row_of_line(with)))) == [0, 1]
    # The block brings no header but <cstddef>: a row that names a
    # `std::vector` has brought its own, and a header's types would reach
    # every wrapper of a library built with -fstandalone-debug.
    @test [m.captures[1] for m in eachmatch(r"#include\s*<([^>]+)>", _VC_OU.ARRAY_PREAMBLE)] == ["cstddef"]
    @test !occursin("std::vector", replace(_VC_OU.ARRAY_PREAMBLE, r"//[^\n]*" => ""))
    # The row states the convention the runtime serves.
    @test occursin("arr_facts<n, $(_VC_OU.ARRAY_VERSION), ", _VC_OU.ARRAY_PREAMBLE)
    @test _VC_CA.CONVENTION == _VC_OU.ARRAY_VERSION
    @test _VC_OU.ARRAY_VERSION in _VC_CA.SERVED
    # The shared preamble is every C++ library's: this block is not in it.
    @test !occursin("arr_", _VC_OU.PREAMBLE)
    # A row is the first kind it is marked.
    @test _VC_OU.row_kind(merge(arr, Dict("view" => true))) === :view
    @test _VC_OU.row_kind(merge(arr, Dict("function" => true))) === :function
    @test _VC_OU.helper("arrmake", 7) == "replibuild_own_arrmake_7"
end

# IR as clang writes it for a row: the instantiations whose names state the
# facts, and the row's functions. `arr` is `(flags, codes, leaf)` or `nothing`.
function _vc_ir(dir, rows; version = _VC_OU.ARRAY_VERSION)
    path = joinpath(dir, "own.ll")
    open(path, "w") do io
        println(io, "target triple = \"x86_64-pc-linux-gnu\"")
        for (id, size, flags, arr) in rows
            println(io, "define weak_odr dso_local void @_ZN16replibuild_force9own_factsILy$(id)ELy$(size)ELy8ELy$(flags)EEEvv() #0 comdat {\n  ret void\n}")
            if arr !== nothing
                (aflags, codes, leaf) = arr
                println(io, "define weak_odr dso_local void @_ZN16replibuild_force9arr_factsILy$(id)ELy$(version)ELy$(aflags)ENS_9arr_codesIJ",
                        join(("Ly$(c)E" for c in codes)), "EEEEEvv() #0 comdat {\n  ret void\n}")
                println(io, "define weak_odr dso_local void @_ZN16replibuild_force8arr_leafILy$(id)E$(leaf)EEvv() #0 comdat {\n  ret void\n}")
            end
            for k in ("end", "copy", "move", "arrmake", "arrdata")
                println(io, "define dso_local i32 @$(_VC_OU.helper(k, id))(ptr noundef %0) #1 {\n  ret i32 0\n}")
            end
        end
    end
    return path
end
# What a demangler prints for the leaf symbols above.
const _VC_LEAVES = Dict("i" => "int", "N3vec2PtE" => "vec::Pt", "c" => "char", "v" => "void", "e" => "long double",
                        "N3vec5TokenE" => "vec::Token")
_vc_demangle(sym) = (m = match(r"^_ZN16replibuild_force8arr_leafILy(\d+)E(.+)EEvv$", sym);
                     m === nothing ? nothing : "void replibuild_force::arr_leaf<$(m.captures[1])ull, $(_VC_LEAVES[m.captures[2]])>()")

@testset "the compiler's answer decides" begin
    mktempdir() do dir
        row(id, key; kw...) = merge(Dict{String,Any}("id" => id, "key" => key, "expr" => "std::" * key, "from" => "parameter 1 of f$id",
                                                     "headers" => String["<vector>"], "c_type" => key, "ret" => false, "bytes" => 24,
                                                     "array" => true, "array_key" => key, "array_only" => true),
                                    Dict{String,Any}(String(k) => v for (k, v) in kw))
        # 0: ints. 1: points, two levels. 2: strings. 3: `vector<bool>`, taken
        # by reference alone. 4: `vector<bool>` under another key, returned by
        # value too. 5: tokens, which are not plain data. 6: a row whose unit
        # states no array facts. 7: codes that do not add up.
        ir = _vc_ir(dir, [(0, 24, 7, (19, [1, 4, 4, 2], "i")),
                          (1, 24, 7, (19, [2, 24, 16, 8, 12], "N3vec2PtE")),
                          (2, 24, 7, (27, [2, 32, 1, 1, 13], "c")),
                          (3, 40, 7, (0, Int[], "v")),
                          (4, 40, 7, (0, Int[], "v")),
                          (5, 24, 7, (1, [1, 4, 4, 12], "N3vec5TokenE")),
                          (6, 24, 7, nothing),
                          (7, 24, 7, (19, [2, 4, 4, 2], "i"))])
        facts = _VC_OU.arr_facts(ir)
        @test facts[0] == (version = 1, flags = 19, codes = [1, 4, 4, 2])
        @test facts[1].codes == [2, 24, 16, 8, 12]
        @test facts[3] == (version = 1, flags = 0, codes = Int[])
        @test !haskey(facts, 6)
        @test isempty(_VC_OU.arr_facts(joinpath(dir, "absent.ll")))
        leaves = _VC_OU.arr_leaves(ir; demangle = _vc_demangle)
        @test leaves == Dict(0 => "int", 1 => "vec::Pt", 2 => "char", 5 => "vec::Token", 7 => "int")
        # A symbol the demangler cannot read states no leaf.
        @test isempty(_VC_OU.arr_leaves(ir; demangle = _ -> nothing))
        # The real demangler reads the same names, on a host that has one.
        if RepliBuild.Compiler._demangle("_ZN16replibuild_force8arr_leafILy1EN3vec2PtEEEvv") !== nothing
            @test _VC_OU.arr_leaves(ir)[1] == "vec::Pt"
        end

        plan = Dict{String,Any}("rows" => Any[row(0, _VC_INT), row(1, _VC_PTS), row(2, _VC_STRS),
                                              row(3, _VC_BOOL; bytes = 40),
                                              row(4, "std::" * _VC_BOOL; bytes = 40, array_only = false),
                                              row(5, _vc_vec("vec::Token")), row(6, "Odd"), row(7, "Short")],
                                "skipped" => Any[])
        _VC_OU.checked!(plan, ir; demangle = _vc_demangle)
        kept = Dict(r["key"] => r for r in plan["rows"])
        @test sort!(collect(keys(kept))) == sort([_VC_INT, _VC_PTS, _VC_STRS, "std::" * _VC_BOOL, _vc_vec("vec::Token")])
        @test kept[_VC_INT]["arr"] == Dict{String,Any}("version" => 1, "flags" => 19, "codes" => [1, 4, 4, 2], "leaf" => "int")
        @test kept[_VC_PTS]["arr"]["leaf"] == "vec::Pt"
        # `std::vector<bool>` has no array facts: the row written for the two
        # functions alone is gone, the one something crosses by value keeps
        # its three, and both are named with the reason.
        @test !haskey(kept["std::" * _VC_BOOL], "arr")
        why = Dict(s["key"] => s["reason"] for s in plan["skipped"])
        @test why[_VC_BOOL] == _VC_OU.NOT_AN_ARRAY
        @test why["Odd"] == _VC_OU.NOT_AN_ARRAY && why["Short"] == _VC_OU.NOT_AN_ARRAY
        @test sort!(String[n["key"] for n in plan["not_arrays"]]) == sort(["Odd", "Short", _VC_BOOL, "std::" * _VC_BOOL])
        # By its facts, not by its name: the same key with an array's facts is an array.
        named = Dict{String,Any}("rows" => Any[row(0, _VC_BOOL)], "skipped" => Any[])
        _VC_OU.checked!(named, ir; demangle = _vc_demangle)
        @test haskey(only(named["rows"]), "arr") && isempty(named["not_arrays"])
        # A unit built under another convention is not this one's.
        other = _vc_ir(mktempdir(), [(0, 24, 7, (19, [1, 4, 4, 2], "i"))]; version = _VC_OU.ARRAY_VERSION + 1)
        stale = Dict{String,Any}("rows" => Any[row(0, _VC_INT)], "skipped" => Any[])
        _VC_OU.checked!(stale, other; demangle = _vc_demangle)
        @test isempty(stale["rows"]) && stale["skipped"][1]["reason"] == _VC_OU.NOT_AN_ARRAY
        # A size other than the library's is another type: refused, as any row.
        wrong = Dict{String,Any}("rows" => Any[row(0, _VC_INT; bytes = 32)], "skipped" => Any[])
        _VC_OU.checked!(wrong, ir; demangle = _vc_demangle)
        @test isempty(wrong["rows"]) && occursin("24 bytes where the library's is 32", wrong["skipped"][1]["reason"])

        md = _VC_OU.metadata(plan, Dict{String,Any}(), _vc_abi(_VC_BOOL))
        a = md["arrays"]
        @test sort!(collect(keys(a))) == sort([_VC_INT, _VC_PTS, _VC_STRS, _vc_vec("vec::Token")])
        @test a[_VC_INT] == Dict{String,Any}(
            "version" => 1, "size" => 24, "align" => 8, "ends" => true, "copy" => true, "move" => true,
            "end_symbol" => "replibuild_own_end_0", "copy_symbol" => "replibuild_own_copy_0",
            "move_symbol" => "replibuild_own_move_0", "make_symbol" => "replibuild_own_arrmake_0",
            "data_symbol" => "replibuild_own_arrdata_0", "builds" => true, "view" => false, "text" => false,
            "plain" => true, "writes" => false, "depth" => 1, "strides" => Int[],
            "leaf" => Dict{String,Any}("size" => 4, "align" => 4, "kind" => 2, "type" => "int"),
            "from" => "parameter 1 of f0")
        @test (a[_VC_PTS]["depth"], a[_VC_PTS]["strides"], a[_VC_PTS]["leaf"]["kind"], a[_VC_PTS]["leaf"]["type"]) ==
              (2, [24], 12, "vec::Pt")
        @test (a[_VC_STRS]["text"], a[_VC_STRS]["depth"], a[_VC_STRS]["strides"]) == (true, 2, [32])
        @test (a[_vc_vec("vec::Token")]["plain"], a[_vc_vec("vec::Token")]["builds"]) == (false, false)
        # A row written for the two functions alone has no entry among the
        # types held and ended; one crossed by value has both.
        @test !haskey(md["types"], _VC_INT)
        @test haskey(md["types"], "std::" * _VC_BOOL) && !haskey(a, "std::" * _VC_BOOL)
        @test String[n["key"] for n in md["not_arrays"]] == sort(["Odd", "Short", _VC_BOOL, "std::" * _VC_BOOL])
        @test all(n -> n["reason"] == _VC_OU.NOT_AN_ARRAY, md["not_arrays"])
        # With no array, the metadata has no such table: it is what it was.
        empty_md = _VC_OU.metadata(Dict{String,Any}("rows" => Any[], "skipped" => Any[]), Dict{String,Any}(), Dict{String,Any}())
        @test !haskey(empty_md, "arrays") && !haskey(empty_md, "not_arrays")
        # The two functions have to be in the library, like a row's other three.
        exported = Dict{String,Any}("rows" => Any[merge(row(0, _VC_INT), Dict{String,Any}("flags" => 7, "size" => 24, "align" => 8))],
                                    "skipped" => Any[])
        _VC_OU.exported!(exported, Set(["replibuild_own_end_0", "replibuild_own_copy_0", "replibuild_own_move_0",
                                        "replibuild_own_arrmake_0"]))
        @test isempty(exported["rows"]) && occursin("does not export", exported["skipped"][1]["reason"])
    end
end

# The metadata's entry for an array, as the build writes it.
function _vc_entry(id; depth = 1, strides = Int[], kind = 2, size = 4, align = 4, type = "int", text = false,
                   plain = true, builds = true, view = false, version = 1, osize = 24, oalign = 8)
    return Dict{String,Any}(
        "version" => version, "size" => osize, "align" => oalign, "ends" => true, "copy" => true, "move" => true,
        "end_symbol" => "replibuild_own_end_$id", "copy_symbol" => "replibuild_own_copy_$id",
        "move_symbol" => "replibuild_own_move_$id", "make_symbol" => "replibuild_own_arrmake_$id",
        "data_symbol" => "replibuild_own_arrdata_$id", "builds" => builds, "view" => view, "text" => text,
        "plain" => plain, "writes" => false, "depth" => depth, "strides" => strides,
        "leaf" => Dict{String,Any}("size" => size, "align" => align, "kind" => kind, "type" => type), "from" => "a row")
end

@testset "the wrapper's plan for an array" begin
    value_struct = n -> n == "Pt"
    plan(key, entry; structs = _VC_STRUCTS, vs = value_struct) =
        _VC_W._array_plan("const $key&", Dict{String,Any}(key => entry), structs; value_struct = vs)
    @testset "what a Julia vector is taken as" begin
        p = plan(_VC_INT, _vc_entry(8))
        @test (p.jtype, p.vector, p.elem, p.depth, p.builds, p.kind.id, p.kind.size) ==
              ("Vector{Int32}", "AbstractVector{Int32}", "Int32", 1, true, 8, 24)
        @test (p.make_symbol, p.data_symbol, p.leaf_size, p.text, p.strides) ==
              ("replibuild_own_arrmake_8", "replibuild_own_arrdata_8", 4, false, Int[])
        @test plan(_VC_DBL, _vc_entry(1; kind = 4, size = 8, align = 8, type = "double")).jtype == "Vector{Cdouble}"
        @test plan(_vc_vec("unsigned char"), _vc_entry(1; kind = 3, size = 1, align = 1)).jtype == "Vector{UInt8}"
        @test plan(_vc_vec("char"), _vc_entry(1; kind = 13, size = 1, align = 1)).jtype == "Vector{Cchar}"
        @test plan(_vc_vec("vec::Color"), _vc_entry(1; kind = 9, size = 1, align = 1)).jtype == "Vector{UInt8}"
        @test plan(_vc_vec("vec::Color"), _vc_entry(1; kind = 8, size = 4)).jtype == "Vector{Int32}"
        @test plan(_vc_vec("const vec::Pt *"), _vc_entry(1; kind = 5, size = 8, align = 8)).jtype == "Vector{Ptr{Cvoid}}"
        # A class element is the struct of this module it is filed under.
        pt = plan(_VC_PT, _vc_entry(31; kind = 12, size = 16, align = 8, type = "vec::Pt"))
        @test (pt.jtype, pt.vector, pt.leaf_size) == ("Vector{Pt}", "AbstractVector{Pt}", 16)
        # Levels of arrays, and a level that is text.
        pts = plan(_VC_PTS, _vc_entry(22; depth = 2, strides = [24], kind = 12, size = 16, align = 8, type = "vec::Pt"))
        @test (pts.jtype, pts.vector, pts.depth, pts.strides) ==
              ("Vector{Vector{Pt}}", "AbstractVector{<:AbstractVector{Pt}}", 2, [24])
        deep = plan(_vc_vec("std::" * _vc_vec("std::" * _VC_INT)), _vc_entry(20; depth = 3, strides = [24, 24]))
        @test (deep.jtype, deep.vector) == ("Vector{Vector{Vector{Int32}}}", "AbstractVector{<:AbstractVector{<:AbstractVector{Int32}}}")
        strs = plan(_VC_STRS, _vc_entry(16; depth = 2, strides = [32], kind = 13, size = 1, align = 1, type = "char", text = true))
        @test (strs.jtype, strs.vector, strs.text, strs.leaf_size) ==
              ("Vector{String}", "AbstractVector{<:AbstractString}", true, 1)
        # An array that cannot be built from elements is still read.
        @test plan(_VC_INT, _vc_entry(8; builds = false)).builds == false
    end
    @testset "what is described and not carried says why" begin
        why(key, entry; kw...) = (r = plan(key, entry; kw...); r isa String ? r : "carried")
        @test occursin("not plain data", why(_vc_vec("vec::Token"), _vc_entry(35; kind = 12, plain = false, builds = false, type = "vec::Token")))
        @test occursin("16-byte floating-point value", why(_vc_vec("long double"), _vc_entry(13; kind = 4, size = 16, align = 16, type = "long double")))
        @test occursin("16-byte integer", why(_vc_vec("__int128"), _vc_entry(1; kind = 2, size = 16, align = 16)))
        @test occursin("aligned to 32 bytes", why(_vc_vec("vec::Wide"), _vc_entry(1; kind = 12, size = 32, align = 32, type = "vec::Wide")))
        @test occursin("is a view", why(_VC_INT, _vc_entry(1; view = true)))
        @test occursin("it is text", why(_VC_INT, _vc_entry(1; kind = 13, size = 1, align = 1, text = true)))
        @test occursin("convention 2", why(_VC_INT, _vc_entry(1; version = 2)))
        @test occursin("is not one the wrapper holds", why(_VC_INT, _vc_entry(1; oalign = 32)))
        # A class element with no struct here, a struct of another size, a
        # name several types share, a record the module emits mutable.
        pt(; kw...) = _vc_entry(31; kind = 12, size = 16, align = 8, type = "vec::Pt", kw...)
        @test occursin("no struct for its element type `vec::Gone`", why(_VC_PT, pt(type = "vec::Gone")))
        @test occursin("could not be read", why(_VC_PT, merge(pt(), Dict("leaf" => Dict{String,Any}("size" => 16, "align" => 8, "kind" => 12, "type" => nothing)))))
        @test occursin("16 byte(s) to the compiler", why(_VC_PT, pt(); structs = Dict{String,Any}("Pt" => merge(_VC_STRUCTS["Pt"], Dict("byte_size" => "0x18")))))
        @test occursin("several types", why(_VC_PT, pt(); structs = Dict{String,Any}("Pt" => merge(_VC_STRUCTS["Pt"], Dict("conflict" => true)))))
        @test occursin("no plain struct", why(_VC_PT, pt(); vs = _ -> false))
        # Every reason names the type.
        @test startswith(why(_VC_INT, _vc_entry(1; view = true)), "C++ `$_VC_INT` takes no Julia vector")
    end
    @testset "with no answer, nothing" begin
        @test _VC_W._array_plan("const $_VC_INT&", Dict{String,Any}(), _VC_STRUCTS) === nothing
        @test _VC_W._array_plan("const $_VC_BOOL&", Dict{String,Any}(_VC_INT => _vc_entry(8)), _VC_STRUCTS) === nothing
        @test _VC_W._array_plan("int", Dict{String,Any}(_VC_INT => _vc_entry(8)), _VC_STRUCTS) === nothing
        # A demangler writes `A<B<int> >` or `A<B<int>>`; the DWARF one of them.
        structs = Dict{String,Any}("Box<Pair<int> >" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x8", "members" => Any[]))
        p = _VC_W._array_plan(_vc_vec("ns::Box<Pair<int> >"), Dict{String,Any}(
                _vc_vec("ns::Box<Pair<int> >") => _vc_entry(4; kind = 12, size = 8, align = 4, type = "ns::Box<Pair<int>>")),
            structs; value_struct = _ -> true)
        @test p isa NamedTuple && p.jtype == "Vector{$(_VC_W._sanitize_cpp_type_name("Box<Pair<int> >"))}"
    end
end

@testset "the signature: what a position takes" begin
    @test _VC_W._array_param_spelling("Any") == "Any"
    @test _VC_W._array_param_spelling("Ref{vector_int}") == "Union{AbstractVector, Ref{vector_int}}"
    p = _VC_W._array_plan("const $_VC_INT&", Dict{String,Any}(_VC_INT => _vc_entry(8)), _VC_STRUCTS)
    strict = _VC_W._array_strict(p, "Ptr{Cvoid}")
    @test startswith(strict, "Union{AbstractVector{Int32}, Ptr{Cvoid}, NTuple{24, UInt8}, Base.RefValue{NTuple{24, UInt8}}, ")
    @test occursin("RepliBuild.CxxObjects.Owned{NTuple{24, UInt8}}", strict)
    @test Core.eval(Main, Meta.parse(strict)) isa Union
    @test Cint[1] isa Core.eval(Main, Meta.parse(strict)) && !([1.0] isa Core.eval(Main, Meta.parse(strict)))

    @testset "where another overload takes the same vector" begin
        f(name, mangled, c, j) = _vc_fn(mangled, "vec::$name(…)", "int", [("a", c, j)]; name = name)
        fns = Any[f("pick", "_ZN3vec4pickEPKi", "const int*", "Ptr{Cint}"),
                  f("pick", "_ZN3vec4pickERKSt6vectorIiSaIiEE", "const $_VC_INT&", "Ref{$_VC_INT}"),
                  f("kind_of", "_ZN3vec7kind_ofERKSt6vectorIiSaIiEE", "const $_VC_INT&", "Ref{$_VC_INT}"),
                  f("kind_of", "_ZN3vec7kind_ofERKSt6vectorIdSaIdEE", "const $_VC_DBL&", "Ref{$_VC_DBL}"),
                  f("same", "_ZN3vec4sameERKSt6vectorIlSaIlEE", "const $(_vc_vec("long"))&", "Ref{x}"),
                  f("same", "_ZN3vec4sameERKSt6vectorIxSaIxEE", "const $(_vc_vec("long long"))&", "Ref{y}"),
                  f("lone", "_ZN3vec4loneERKSt6vectorIiSaIiEE", "const $_VC_INT&", "Ref{$_VC_INT}"),
                  f("anyp", "_ZN3vec4anypEPv", "void*", "Ptr{Cvoid}"),
                  f("anyp", "_ZN3vec4anypERKSt6vectorIiSaIiEE", "const $_VC_INT&", "Ref{$_VC_INT}")]
        # A pointer beside an array the function writes, and two overloads
        # with the same array at their last position (the shape of Clipper2's
        # `Execute(…, PolyTree64&, Paths64&)` beside `Execute(…, Paths64&, Paths64&)`).
        push!(fns, f("place", "_ZN3vec5placeEPi", "int*", "Ptr{Cint}"),
                   f("place", "_ZN3vec5placeERSt6vectorIiSaIiEE", "$_VC_INT&", "Ref{$_VC_INT}"),
                   _vc_fn("_ZN3vec5routeERNS_2PtERSt6vectorIiSaIiEE", "vec::route(…)", "int",
                          [("p", "Pt&", "Ref{Pt}"), ("log", "$_VC_INT&", "Ref{$_VC_INT}")]; name = "route"),
                   _vc_fn("_ZN3vec5routeERSt6vectorINS_2PtESaIS1_EERS0_IiSaIiEE", "vec::route(…)", "int",
                          [("path", "$_VC_PT&", "Ref{$_VC_PT}"), ("log", "$_VC_INT&", "Ref{$_VC_INT}")]; name = "route"))
        # What a position takes a Julia vector as at a strict position, and
        # what takes it: an array's own vector type under its key, a pointer's
        # `AbstractVector{T}` as a pointer.
        key_of(c) = _VC_FG.array_key(c)
        at(c, ct) = occursin("vector<int", c) ? ("AbstractVector{Int32}", key_of(c)) :
                    occursin("vector<double", c) ? ("AbstractVector{Float64}", key_of(c)) :
                    occursin("vector<long", c) ? ("AbstractVector{Int64}", key_of(c)) :
                    occursin("vector<vec::Pt", c) ? ("AbstractVector{Pt}", key_of(c)) :
                    ct == "Ptr{Cint}" ? ("AbstractVector{Int32}", "pointer") : nothing
        got = _VC_W._array_overload_positions(fns, (j, c) -> j, at)
        # The vector goes to the pointer, as it did (the array is what yields,
        # read or written); two array TYPES of one Julia element type take
        # none; two of different elements both take theirs; so does an array
        # beside a `void*`, and the same array at one position of two overloads.
        @test got == Dict("_ZN3vec4pickERKSt6vectorIiSaIiEE" => Set([1]),
                          "_ZN3vec5placeERSt6vectorIiSaIiEE" => Set([1]),
                          "_ZN3vec4sameERKSt6vectorIlSaIlEE" => Set([1]), "_ZN3vec4sameERKSt6vectorIxSaIxEE" => Set([1]))
        # One function listed twice is one.
        @test isempty(_VC_W._array_overload_positions(Any[fns[7], fns[7]], (j, c) -> j, at))
    end

    @testset "one that reads beside one that writes" begin
        f(name, mangled, params) = _vc_fn(mangled, "vec::$name(…)", "int", params; name = name)
        reads(c) = _VC_FG.array_key(c) !== nothing && _VC_FG.array_position(c) in (:value, :const_ref, :rvalue_ref)
        writes(c) = _VC_FG.array_key(c) !== nothing && _VC_FG.array_position(c) === :ref
        shadowed(fns) = _VC_W._array_const_shadowed(fns, writes, reads)
        r = f("tally", "_ZN3vec5tallyERKSt6vectorIiSaIiEE", [("v", "const $_VC_INT&", "Ref{$_VC_INT}")])
        w = f("tally", "_ZN3vec5tallyERSt6vectorIiSaIiEE", [("v", "$_VC_INT&", "Ref{$_VC_INT}")])
        # C++ gives a vector that is not const to the overload that may write
        # it: that one is wrapped, whichever comes first in the metadata.
        @test shadowed(Any[r, w]) == Set(["_ZN3vec5tallyERKSt6vectorIiSaIiEE"])
        @test shadowed(Any[w, r]) == Set(["_ZN3vec5tallyERKSt6vectorIiSaIiEE"])
        # By value beside the reference, and with other parameters the same.
        v = f("tally", "_ZN3vec5tallyESt6vectorIiSaIiEE", [("v", _VC_INT, _VC_INT)])
        @test shadowed(Any[v, w]) == Set(["_ZN3vec5tallyESt6vectorIiSaIiEE"])
        r2 = f("log", "_ZN3vec3logEiRKSt6vectorIiSaIiEE", [("n", "int", "Cint"), ("v", "const $_VC_INT&", "Ref{$_VC_INT}")])
        w2 = f("log", "_ZN3vec3logEiRSt6vectorIiSaIiEE", [("n", "int", "Cint"), ("v", "$_VC_INT&", "Ref{$_VC_INT}")])
        @test shadowed(Any[r2, w2]) == Set(["_ZN3vec3logEiRKSt6vectorIiSaIiEE"])
        # Not twins: another parameter differs, another name, another element,
        # or nothing writes.
        l2 = f("log", "_ZN3vec3logElRSt6vectorIiSaIiEE", [("n", "long", "Clong"), ("v", "$_VC_INT&", "Ref{$_VC_INT}")])
        @test isempty(shadowed(Any[r2, l2]))
        @test isempty(shadowed(Any[r, f("other", "_ZN3vec5otherERSt6vectorIiSaIiEE", [("v", "$_VC_INT&", "Ref{$_VC_INT}")])]))
        @test isempty(shadowed(Any[r, f("tally", "_ZN3vec5tallyERSt6vectorIdSaIdEE", [("v", "$_VC_DBL&", "Ref{$_VC_DBL}")])]))
        @test isempty(shadowed(Any[r, v]))
        # A type that takes no Julia vector either way is left to what it was.
        @test isempty(_VC_W._array_const_shadowed(Any[r, w], _ -> false, _ -> false))
    end
end

@testset "what the wrapper writes" begin
    p = _VC_W._array_plan("const $_VC_PTS&", Dict{String,Any}(
            _VC_PTS => _vc_entry(22; depth = 2, strides = [24], kind = 12, size = 16, align = 8, type = "vec::Pt")),
        _VC_STRUCTS; value_struct = n -> n == "Pt")
    @testset "the constants, from the final text" begin
        text = "x = RepliBuild.CxxArrays.read(Vector{Vector{Pt}}, _RB_ARR_22, ptr)\n"
        chunk = _VC_W._array_shape_chunk(text, Dict{Int,Any}(22 => p, 5 => p))
        @test occursin("const _RB_ARR_22 = RepliBuild.CxxArrays.Shape(_RB_OWN_22, 1, 2, Int[24], false, 16, " *
                       "\"replibuild_own_arrmake_22\", \"replibuild_own_arrdata_22\", LIBRARY_PATH)\n", chunk)
        # Only what the text names; and it names the kind it is made of.
        @test !occursin("_RB_ARR_5", chunk)
        @test _VC_W._array_shape_chunk("no array here", Dict{Int,Any}(22 => p)) == ""
        @test_throws ErrorException _VC_W._array_shape_chunk("_RB_ARR_9", Dict{Int,Any}(22 => p))
        kinds = _VC_W._ownership_kind_chunk(chunk, Dict{Int,Any}(22 => p.kind))
        @test occursin("const _RB_OWN_22 = RepliBuild.CxxObjects.Kind(", kinds)
    end
    @testset "a return by const reference: the vector, and the address" begin
        pair = _VC_W._array_ref_wrapper_pair("grid", "this::Any", "    # how\n    ", "CALL", p; doc_comment = "\"\"\"doc\"\"\"")
        @test occursin("function grid(this::Any)::Vector{Vector{Pt}}\n", pair)
        @test occursin("ptr = Base.convert(Ptr{Cvoid}, CALL)\n", pair)
        @test occursin("return RepliBuild.CxxArrays.read(Vector{Vector{Pt}}, _RB_ARR_22, ptr)\n", pair)
        @test occursin("function grid_ptr(this::Any)\n    # how\n    return CALL\nend\n", pair)
        @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(pair).args)
        alone = _VC_W._array_ref_wrapper_pair("grid", "this::Any", "    # how\n    ", "CALL", p; with_ptr = false)
        @test !occursin("function grid_ptr", alone) && occursin("is not offered as `grid_ptr`", alone)
        @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(alone).args)
    end
    @testset "a return by value: the vector, and the object" begin
        pair = _VC_W._array_value_wrapper_pair("grid", "n::Integer", "# how", "    READ", "    HELD", p; doc_comment = "\"\"\"doc\"\"\"")
        @test occursin("function grid(n::Integer)::Vector{Vector{Pt}}\n    # how\n    READ\nend\n", pair)
        @test occursin("function grid_held(n::Integer)\n    # how\n    HELD\nend\n", pair)
        @test occursin("grid_held(n::Integer) -> RepliBuild.CxxObjects.Owned{NTuple{24, UInt8}}", pair)
        @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(pair).args)
        alone = _VC_W._array_value_wrapper_pair("grid", "n::Integer", "# how", "    READ", nothing, p)
        @test !occursin("grid_held", alone)
    end
    @testset "the docstring says what comes back" begin
        doc = "\"\"\"\n    f(n::Integer) -> NTuple{24, UInt8}\n\nWrapper for `f`\n\n# Returns\n- `NTuple{24, UInt8}`\n\n# Metadata\n\"\"\""
        out = _VC_W._array_return_doc(doc, "Vector{Vector{Pt}}")
        @test occursin("f(n::Integer) -> Vector{Vector{Pt}}\n", out)
        @test occursin("- `Vector{Vector{Pt}}`: a copy of the C++ array's elements.", out)
        @test _VC_W._array_return_doc("", "Vector{Pt}") == ""
    end
end

# ── The runtime, on an array made of Julia memory ───────────────────────────
# A stand-in for the two functions the build compiles: an "array" is 24 bytes
# holding a pointer to its elements and their count, the builder copies the
# elements it is given, and the reader hands back where they are.
struct _VCFake
    data::Ptr{Cvoid}
    n::Csize_t
    live::Csize_t
end
const _VC_MADE = Ref(0)
const _VC_ENDED = Ref(0)
const _VC_FAIL = Ref(0)          # what the next build answers, when not 0
function _vc_make(d::Ptr{Cvoid}, p::Ptr{Cvoid}, n::Csize_t)::Cint
    _VC_FAIL[] == 0 || return Cint(_VC_FAIL[])
    buf = Libc.malloc(max(4n, 1))
    n == 0 || unsafe_copyto!(Ptr{UInt8}(buf), Ptr{UInt8}(p), 4n)
    unsafe_store!(Ptr{_VCFake}(d), _VCFake(buf, n, 1))
    _VC_MADE[] += 1
    return Cint(0)
end
function _vc_data(o::Ptr{Cvoid}, level::Csize_t, out::Ptr{_VC_CA.In})::Cint
    level == 0 || return Cint(2)
    f = unsafe_load(Ptr{_VCFake}(o))
    unsafe_store!(out, _VC_CA.In(f.data, f.n))
    return Cint(0)
end
function _vc_end(o::Ptr{Cvoid})::Cvoid
    f = unsafe_load(Ptr{_VCFake}(o))
    Libc.free(f.data)
    _VC_ENDED[] += 1
    return nothing
end
_vc_copy(d::Ptr{Cvoid}, s::Ptr{Cvoid})::Cint = Cint(2)

function _vc_shape(; depth = 1, strides = Int[], text = false, leaf = 4)
    k = _VC_CO.Kind("vector<int>", 24, 8, true, true, true, "end", "copy", "move")
    k.ender = @cfunction(_vc_end, Cvoid, (Ptr{Cvoid},))
    k.copier = @cfunction(_vc_copy, Cint, (Ptr{Cvoid}, Ptr{Cvoid}))
    k.mover = k.copier
    k.process = _VC_CO._PROCESS[]
    s = _VC_CA.Shape(k, 1, depth, strides, text, leaf, "make", "data", "no-such-library")
    s.maker = @cfunction(_vc_make, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t))
    s.reader = @cfunction(_vc_data, Cint, (Ptr{Cvoid}, Csize_t, Ptr{_VC_CA.In}))
    s.process = _VC_CO._PROCESS[]
    return s
end

# What a C++ function does to the vector it was given: other elements, and as
# many as it likes.
function _vc_leave!(p::Ptr{Cvoid}, v::Vector{Cint})
    f = unsafe_load(Ptr{_VCFake}(p))
    Libc.free(f.data)
    buf = Libc.malloc(max(4 * length(v), 1))
    isempty(v) || GC.@preserve v unsafe_copyto!(Ptr{Cint}(buf), pointer(v), length(v))
    unsafe_store!(Ptr{_VCFake}(p), _VCFake(buf, length(v), 1))
    return nothing
end
@noinline _vc_build_and_drop(s) = (_VC_CA.array_arg(Vector{Cint}, NTuple{24, UInt8}, s, Ptr{Cvoid}, false, Cint[1, 2]); nothing)

@testset "the runtime" begin
    T = NTuple{24, UInt8}
    @testset "the Julia type says the shape" begin
        @test (_VC_CA._depth(Vector{Cint}), _VC_CA._depth(Vector{Vector{Cint}}), _VC_CA._depth(Vector{String}),
               _VC_CA._depth(Vector{Vector{String}})) == (1, 2, 2, 3)
        @test (_VC_CA._leaf(Vector{Cint}), _VC_CA._leaf(Vector{Vector{Float64}}), _VC_CA._leaf(Vector{String})) ==
              (Cint, Float64, UInt8)
        @test (_VC_CA._ends_in_text(Vector{Cint}), _VC_CA._ends_in_text(Vector{String}),
               _VC_CA._ends_in_text(Vector{Vector{String}}), _VC_CA._ends_in_text(Vector{Vector{UInt8}})) ==
              (false, true, true, false)
        # A wrapper that names another shape than its library's is refused
        # before anything is built or read.
        s = _vc_shape()
        for J in (Vector{Vector{Cint}}, Vector{Int64}, Vector{String}, Vector{Any})
            @test_throws ErrorException _VC_CA._checked(J, s)
        end
        @test _VC_CA._checked(Vector{Cint}, s) === s
        @test _VC_CA._checked(Vector{Cuint}, s) === s          # the size is what is checked
        @test_throws ErrorException _VC_CA._checked(Vector{String}, _vc_shape(depth = 2, strides = [32], leaf = 1))
        @test _VC_CA._checked(Vector{String}, _vc_shape(depth = 2, strides = [32], text = true, leaf = 1)) isa _VC_CA.Shape
    end
    @testset "what is handed over" begin
        keep = Any[]
        v = Cint[1, 2, 3]
        (p, n) = _VC_CA._lower!(keep, Vector{Cint}, v)
        # A vector of the element type is passed where it is.
        @test (p, n) == (Ptr{Cvoid}(pointer(v)), 3) && keep[1] === v
        # Any other is converted first, and the conversion is what is kept.
        empty!(keep)
        (p, n) = _VC_CA._lower!(keep, Vector{Cint}, 1:4)
        @test n == 4 && keep[1] == Cint[1, 2, 3, 4] && keep[1] isa Vector{Cint} && p == Ptr{Cvoid}(pointer(keep[1]))
        @test_throws InexactError _VC_CA._lower!(Any[], Vector{Cint}, [2^40])
        @test_throws InexactError _VC_CA._lower!(Any[], Vector{Cint}, [1.5])
        @test_throws ArgumentError _VC_CA._lower!(Any[], Vector{Cint}, 3)
        @test_throws ArgumentError _VC_CA._lower!(Any[], Vector{Cint}, "abc")
        # An enumerator is its integer.
        @enum _VCColor::Int32 _vc_red = 0 _vc_green = 5
        @test (_VC_CA._lower!(empty!(keep), Vector{Int32}, [_vc_green, _vc_red]); keep[1]) == Int32[5, 0]
        # A level of arrays is one pointer and count per element.
        empty!(keep)
        a, b = Cint[1, 2], Cint[]
        (p, n) = _VC_CA._lower!(keep, Vector{Vector{Cint}}, [a, b, 7:9])
        ins = keep[end]
        @test n == 3 && ins isa Vector{_VC_CA.In} && p == Ptr{Cvoid}(pointer(ins))
        @test ins[1] == _VC_CA.In(pointer(a), 2) && ins[2].n == 0 && ins[3].n == 3
        @test unsafe_wrap(Array, Ptr{Cint}(ins[3].p), 3) == Cint[7, 8, 9]
        @test_throws ArgumentError _VC_CA._lower!(Any[], Vector{Vector{Cint}}, [1, 2])
        # A level of text is the string's bytes and their count.
        empty!(keep)
        (p, n) = _VC_CA._lower!(keep, Vector{String}, ["ab", SubString("xcdex", 2, 4), ""])
        ins = keep[end]
        @test n == 3 && [x.n for x in ins] == [2, 3, 0]
        @test unsafe_string(Ptr{UInt8}(ins[2].p), 3) == "cde"
        @test_throws ArgumentError _VC_CA._lower!(Any[], Vector{String}, [1])
    end
    @testset "a vector given: built, passed, ended once" begin
        s = _vc_shape()
        (made, ended) = (_VC_MADE[], _VC_ENDED[])
        a = _VC_CA.array_arg(Vector{Cint}, T, s, Ptr{Cvoid}, false, Cint[4, 5, 6])
        @test a isa _VC_CO.Passed{T} && a.temp !== nothing && a.ptr != C_NULL
        f = unsafe_load(Ptr{_VCFake}(a.ptr))
        @test f.n == 3 && unsafe_wrap(Array, Ptr{Cint}(f.data), 3) == Cint[4, 5, 6]
        @test (_VC_MADE[] - made, _VC_ENDED[] - ended) == (1, 0)
        _VC_CO.settle!(a)
        @test _VC_ENDED[] - ended == 1
        # Settled twice, or collected after: not ended again.
        _VC_CO.settle!(a)
        finalize(a.temp)
        @test _VC_ENDED[] - ended == 1
        # By value the same, and a Ref of a Julia vector is the vector.
        for x in (Any[1, 2], Ref(Cint[1, 2]), view(Cint[0, 1, 2], 2:3))
            b = _VC_CA.array_arg(Vector{Cint}, T, s, Ptr{Cvoid}, true, x)
            @test unsafe_load(Ptr{_VCFake}(b.ptr)).n == 2
            _VC_CO.settle!(b)
        end
        @test (_VC_MADE[] - made, _VC_ENDED[] - ended) == (4, 4)
        # A build that fails built nothing: an error, and nothing to end.
        for (rc, what) in ((1, "threw a C++ exception"), (2, "was not built"))
            _VC_FAIL[] = rc
            e = try _VC_CA.array_arg(Vector{Cint}, T, s, Ptr{Cvoid}, false, Cint[1]); nothing catch err; err end
            _VC_FAIL[] = 0
            @test e isa ErrorException && occursin(what, e.msg)
        end
        @test (_VC_MADE[] - made, _VC_ENDED[] - ended) == (4, 4)
        # An element that does not fit is refused before anything is built.
        @test_throws InexactError _VC_CA.array_arg(Vector{Cint}, T, s, Ptr{Cvoid}, false, [2^40])
        @test _VC_MADE[] - made == 4
    end
    @testset "what is no Julia vector passes as it did" begin
        s = _vc_shape()
        made = _VC_MADE[]
        # A pointer, by reference: the address, nothing built, nothing ended.
        p = Ptr{Cvoid}(UInt(0x1000))
        a = _VC_CA.array_arg(Vector{Cint}, T, s, Ptr{RepliBuild.JITManager.Opaque}, false, p)
        @test (a.ptr, a.temp, a.spend) == (p, nothing, nothing)
        # The bytes one was returned as, behind a Ref.
        r = Ref(ntuple(_ -> 0x00, 24))
        a = _VC_CA.array_arg(Vector{Cint}, T, s, Ptr{RepliBuild.JITManager.Opaque}, false, r)
        @test a.ptr == Base.unsafe_convert(Ptr{Cvoid}, r) && a.temp === nothing
        # The STL wrapper's vector is the C++ object itself, never elements.
        cv = RepliBuild.STLWrappers.CppVector{Cint}(p, false, Dict{String,String}(); byte_size = 24)
        @test _VC_CA.is_object(cv) && !_VC_CA.is_object(Cint[1]) && !_VC_CA._elements(cv) && _VC_CA._elements(1:3)
        a = _VC_CA.array_arg(Vector{Cint}, T, s, Ptr{RepliBuild.JITManager.Opaque}, false, cv)
        @test (a.ptr, a.temp) == (p, nothing)
        # What is neither is refused as before.
        @test_throws MethodError _VC_CA.array_arg(Vector{Cint}, T, s, Ptr{RepliBuild.JITManager.Opaque}, false, 3)
        @test_throws MethodError _VC_CA.array_arg(Vector{Cint}, T, s, Ptr{RepliBuild.JITManager.Opaque}, false, "text")
        @test _VC_MADE[] == made
    end
    @testset "a vector read" begin
        s = _vc_shape()
        a = _VC_CA.array_arg(Vector{Cint}, T, s, Ptr{Cvoid}, false, Cint[9, 8, 7])
        got = _VC_CA.read(Vector{Cint}, s, a.ptr)
        @test got == Cint[9, 8, 7] && got isa Vector{Cint}
        # A copy: Julia's own memory.
        @test pointer(got) != unsafe_load(Ptr{_VCFake}(a.ptr)).data
        _VC_CO.settle!(a)
        @test_throws ArgumentError _VC_CA.read(Vector{Cint}, s, C_NULL)
        # A return by value: read where the callee built it, then ended, also
        # when the read throws.
        ended = _VC_ENDED[]
        slot = _VC_CO.slot(T, s.kind, "no-such-library")
        v = Cint[3, 1, 4, 1, 5]
        GC.@preserve v slot _vc_make(Ptr{Cvoid}(pointer_from_objref(slot)), Ptr{Cvoid}(pointer(v)), Csize_t(5))
        @test _VC_CA.take!(Vector{Cint}, s, slot) == v
        @test _VC_ENDED[] - ended == 1 && !_VC_CO.isalive(slot)
        slot = _VC_CO.slot(T, s.kind, "no-such-library")
        GC.@preserve v slot _vc_make(Ptr{Cvoid}(pointer_from_objref(slot)), Ptr{Cvoid}(pointer(v)), Csize_t(5))
        @test_throws ErrorException _VC_CA.take!(Vector{Vector{Cint}}, s, slot)     # not this shape
        @test _VC_ENDED[] - ended == 2
        # An empty one is an empty vector.
        slot = _VC_CO.slot(T, s.kind, "no-such-library")
        GC.@preserve slot _vc_make(Ptr{Cvoid}(pointer_from_objref(slot)), C_NULL, Csize_t(0))
        @test _VC_CA.take!(Vector{Cint}, s, slot) == Cint[]
    end
    @testset "a vector the function writes" begin
        s = _vc_shape()
        inout(x; P = Ptr{Cvoid}) = _VC_CA.array_inout(Vector{Cint}, T, s, P, x)
        (made, ended) = (_VC_MADE[], _VC_ENDED[])
        x = Cint[1, 2, 3]
        a = inout(x)
        @test a isa _VC_CA.InOut{T,Vector{Cint}} && a.target === x && a.temp !== nothing
        # C++ gets a vector of its own, built from a copy of the elements.
        f = unsafe_load(Ptr{_VCFake}(a.ptr))
        @test f.n == 3 && f.data != Ptr{Cvoid}(pointer(x)) && unsafe_wrap(Array, Ptr{Cint}(f.data), 3) == Cint[1, 2, 3]
        # When the call has returned, what it left is written back: the
        # caller's own vector, resized.
        _vc_leave!(a.ptr, Cint[7, 8, 9, 10, 11])
        @test _VC_CA.written!(a, :result) === :result
        @test x == Cint[7, 8, 9, 10, 11] && a.target === x
        _VC_CA.settle!(a)
        @test (_VC_MADE[] - made, _VC_ENDED[] - ended) == (1, 1)
        _VC_CA.settle!(a)                                  # settled twice: ended once
        @test _VC_ENDED[] - ended == 1
        for want in (Cint[5], Cint[], collect(Cint, 1:1000))
            a = inout(x)
            _vc_leave!(a.ptr, want)
            _VC_CA.written!(a, nothing)
            _VC_CA.settle!(a)
            @test x == want
        end
        # A call that throws never reaches `written!`: the vector is as it
        # was, and what was built is ended all the same.
        x = Cint[1, 2]
        ended = _VC_ENDED[]
        a = inout(x)
        _vc_leave!(a.ptr, Cint[9, 9, 9])
        _VC_CA.settle!(a)
        @test x == Cint[1, 2] && _VC_ENDED[] - ended == 1
        # A Vector of another element type: converted in, and the result
        # converted back to its own type.
        y = [10, 20]
        a = inout(y)
        @test unsafe_wrap(Array, Ptr{Cint}(unsafe_load(Ptr{_VCFake}(a.ptr)).data), 2) == Cint[10, 20]
        _vc_leave!(a.ptr, Cint[1, 2, 3])
        _VC_CA.written!(a, 0)
        _VC_CA.settle!(a)
        @test y == [1, 2, 3] && y isa Vector{Int}
        z = Any[1]
        a = inout(z)
        _vc_leave!(a.ptr, Cint[4, 5])
        _VC_CA.written!(a, 0)
        _VC_CA.settle!(a)
        @test z == Any[4, 5] && z isa Vector{Any}
        # An element that does not fit on the way in: nothing is built.
        made = _VC_MADE[]
        @test_throws InexactError inout([2^40])
        @test_throws MethodError inout(Any["text"])
        @test _VC_MADE[] == made
        # A result that does not fit the Julia vector's element type: that
        # error, with the vector as it was.
        u = UInt8[1]
        a = inout(u)
        _vc_leave!(a.ptr, Cint[-5])
        @test_throws InexactError _VC_CA.written!(a, nothing)
        @test u == UInt8[1]
        _VC_CA.settle!(a)
        # A Ref of a Vector is the vector.
        r = Cint[1]
        a = inout(Ref(r))
        @test a.target === r
        _VC_CA.settle!(a)
        # What Julia cannot resize is refused before anything is built.
        made = _VC_MADE[]
        for bad in (1:3, view(Cint[1, 2, 3], 1:2), Ref(1:3))
            e = try inout(bad); nothing catch err; err end
            @test e isa ArgumentError && occursin("collect", e.msg)
        end
        @test _VC_MADE[] == made
        # What the position took before passes as it did: the library writes
        # that object where it is, and nothing is built, written back or ended.
        p = Ptr{Cvoid}(UInt(0x1000))
        ended = _VC_ENDED[]
        a = inout(p; P = Ptr{RepliBuild.JITManager.Opaque})
        @test (a.ptr, a.temp, a.target) == (p, nothing, nothing)
        @test _VC_CA.written!(a, 5) == 5
        _VC_CA.settle!(a)
        cv = RepliBuild.STLWrappers.CppVector{Cint}(p, false, Dict{String,String}(); byte_size = 24)
        a = inout(cv; P = Ptr{RepliBuild.JITManager.Opaque})
        @test (a.ptr, a.temp, a.target) == (p, nothing, nothing)
        @test (_VC_MADE[], _VC_ENDED[]) == (made, ended)
        @test_throws MethodError inout(3; P = Ptr{RepliBuild.JITManager.Opaque})
        @test_throws MethodError inout((1, 2); P = Ptr{RepliBuild.JITManager.Opaque})
    end
    @testset "one vector at two parameters the function writes" begin
        v = Cint[1]
        p = Ptr{Cvoid}(UInt(0x1000))
        @test _VC_CA.distinct_outputs(v, Cint[1]) === nothing
        @test _VC_CA.distinct_outputs(v, p, 3, "x", 1:2) === nothing
        @test_throws ArgumentError _VC_CA.distinct_outputs(v, v)
        @test_throws ArgumentError _VC_CA.distinct_outputs(Cint[2], v, Ref(v))
        # One C++ object at both is one object, as in C++.
        @test _VC_CA.distinct_outputs(p, p) === nothing
    end
    @testset "built and never settled: ended when collected" begin
        # An argument after it was refused before the call was made: nothing
        # settles what was built, and nothing may leak.
        s = _vc_shape()
        ended = _VC_ENDED[]
        _vc_build_and_drop(s)
        for _ in 1:4
            GC.gc(true)
        end
        @test _VC_ENDED[] - ended == 1
    end
end

# ── The wrapper, generated from metadata ────────────────────────────────────
@testset "the wrapper: the signature, the body, the siblings" begin
    f1(name, mangled, c, j; ret = "int") = _vc_fn(mangled, "vec::$name(…)", ret, [("a", c, j)]; name = name)
    fns = Any[deepcopy(f) for f in _VC_FNS]
    # Overloads: by what the vector holds; a pointer beside an array of the
    # same elements; and a by-value pair.
    push!(fns, f1("kind_of", "_ZN3vec7kind_ofERKSt6vectorIiSaIiEE", "const $_VC_INT&", "Ref{$_VC_INT}"))
    push!(fns, f1("kind_of", "_ZN3vec7kind_ofERKSt6vectorIdSaIdEE", "const $_VC_DBL&", "Ref{$_VC_DBL}"))
    push!(fns, f1("pick", "_ZN3vec4pickEPKi", "const int*", "Ptr{Cint}"))
    push!(fns, f1("pick", "_ZN3vec4pickERKSt6vectorIiSaIiEE", "const $_VC_INT&", "Ref{$_VC_INT}"))
    # A function C++ declares noexcept takes its vector the same way.
    quiet = f1("quiet", "_ZN3vec5quietERKSt6vectorIiSaIiEE", "const $_VC_INT&", "Ref{$_VC_INT}")
    quiet["is_noexcept"] = true
    quiet["nounwind"] = true
    push!(fns, quiet)
    # A return by value whose `_held` name, and one by reference whose `_ptr`
    # name, a function of the library has.
    push!(fns, _vc_fn("_ZN3vec4moreEi", "vec::more(int)", _VC_INT, [("n", "int", "Cint")]; name = "more"))
    push!(fns, _vc_fn("_ZN3vec9more_heldEi", "vec::more_held(int)", "int", [("n", "int", "Cint")]; name = "more_held"))
    push!(fns, _vc_fn("_ZN3vec5namesEv", "vec::names()", "const $_VC_INT&", Tuple{String,String,String}[]; name = "names"))
    push!(fns, _vc_fn("_ZN3vec9names_ptrEv", "vec::names_ptr()", "int", Tuple{String,String,String}[]; name = "names_ptr"))
    # `std::vector<bool>` returned by value: held, as before.
    push!(fns, _vc_fn("_ZN3vec4bitsEi", "vec::bits(int)", _VC_BOOL, [("n", "int", "Cint")]; name = "bits"))
    # Vectors the function writes: one, two, a pointer beside one, and one
    # that reads beside its twin that writes (the reader last, where the
    # dedup would have kept it).
    push!(fns, _vc_fn("_ZN3vec6refillERSt6vectorIiSaIiEEi", "vec::refill(…)", "void",
                      [("v", "$_VC_INT&", "Ref{$_VC_INT}"), ("n", "int", "Cint")]; name = "refill"))
    push!(fns, _vc_fn("_ZN3vec8exchangeERSt6vectorIiSaIiEES3_", "vec::exchange(…)", "void",
                      [("a", "$_VC_INT&", "Ref{$_VC_INT}"), ("b", "$_VC_INT&", "Ref{$_VC_INT}")]; name = "exchange"))
    push!(fns, _vc_fn("_ZN3vec5splitERKSt6vectorINS_2PtESaIS1_EERS0_IS3_SaIS3_EE", "vec::split(…)", "void",
                      [("from", "const $_VC_PT&", "Ref{$_VC_PT}"), ("out", "$_VC_PTS&", "Ref{$_VC_PTS}")]; name = "split"))
    push!(fns, f1("place", "_ZN3vec5placeEPi", "int*", "Ptr{Cint}"))
    push!(fns, f1("place", "_ZN3vec5placeERSt6vectorIiSaIiEE", "$_VC_INT&", "Ref{$_VC_INT}"))
    push!(fns, f1("tally", "_ZN3vec5tallyERSt6vectorIiSaIiEE", "$_VC_INT&", "Ref{$_VC_INT}"))
    push!(fns, f1("tally", "_ZN3vec5tallyERKSt6vectorIiSaIiEE", "const $_VC_INT&", "Ref{$_VC_INT}"))
    push!(fns, f1("set_bits", "_ZN3vec8set_bitsERSt6vectorIbSaIbEE", "$_VC_BOOL&", "Ref{$_VC_BOOL}"))
    # One that writes a vector and returns one by value.
    push!(fns, _vc_fn("_ZN3vec10take_evensERSt6vectorIiSaIiEE", "vec::take_evens(…)", _VC_INT,
                      [("v", "$_VC_INT&", "Ref{$_VC_INT}")]; name = "take_evens"))

    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "vec"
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
    lib = abspath(first(filter(p -> occursin("libjulia", basename(p)), Base.Libc.Libdl.dllist())))
    held(id, size) = Dict{String,Any}("size" => size, "align" => 8, "ends" => true, "copy" => true, "move" => true, "bitwise" => false,
                                      "end_symbol" => "replibuild_own_end_$id", "copy_symbol" => "replibuild_own_copy_$id",
                                      "move_symbol" => "replibuild_own_move_$id", "from" => "a row")
    arrays = Dict{String,Any}(
        _VC_INT => _vc_entry(8),
        _VC_DBL => _vc_entry(5; kind = 4, size = 8, align = 8, type = "double"),
        _VC_PT => _vc_entry(31; kind = 12, size = 16, align = 8, type = "vec::Pt"),
        _VC_PTS => _vc_entry(22; depth = 2, strides = [24], kind = 12, size = 16, align = 8, type = "vec::Pt"))
    own(arrays) = merge(Dict{String,Any}("types" => Dict{String,Any}(_VC_INT => held(8, 24), _VC_BOOL => held(0, 40)), "skipped" => Any[],
                                         "not_arrays" => Any[Dict{String,Any}("key" => _VC_BOOL, "reason" => _VC_OU.NOT_AN_ARRAY)]),
                        arrays === nothing ? Dict{String,Any}() : Dict{String,Any}("arrays" => arrays))
    meta(o) = merge(Dict{String,Any}("functions" => deepcopy(fns), "globals" => Dict{String,Any}(),
                                     "struct_definitions" => deepcopy(_VC_STRUCTS), "record_abi" => deepcopy(_VC_ABI)),
                    o === nothing ? Dict{String,Any}() : Dict{String,Any}("ownership" => o))
    gen(o) = (res = redirect_stdout(devnull) do
                  _VC_W.generate_introspective_module_cpp(cfg, lib, meta(o), "Vec", _VC_W.create_type_registry(cfg), true)
              end; res isa Tuple ? String(first(res)) : String(res))
    code = gen(own(arrays))
    ex = Meta.parseall(code)
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)
    sig(name) = [String(m.captures[1]) for m in eachmatch(Regex("\nfunction " * name * "\\(([^\n]*)\\)(?:::[^\n]+)?\n"), code)]
    body(name) = (m = match(Regex("\nfunction " * name * "\\([^\n]*\n(.*?)\nend\n", "s"), code);
                  m === nothing ? "no function $name" : String(m.captures[1]))
    returns(name) = (m = match(Regex("\nfunction " * name * "\\([^\n]*\\)::([^\n]+)\n"), code); m === nothing ? "" : String(m.captures[1]))

    @testset "a vector by reference, by value and by rvalue reference" begin
        @test sig("sum") == ["v::Any"]
        b = body("sum")
        @test occursin("_rb_a1 = RepliBuild.CxxArrays.array_arg(Vector{Int32}, NTuple{24, UInt8}, _RB_ARR_8, " *
                       "Ptr{RepliBuild.JITManager.Declared{:var\"vector<int, std::allocator<int> >\"}}, false, v)", b) ||
              occursin(r"_rb_a1 = RepliBuild\.CxxArrays\.array_arg\(Vector\{Int32\}, NTuple\{24, UInt8\}, _RB_ARR_8, Ptr\{\w+\}, false, v\)", b)
        # Given to the call by its address, held for it, and ended after it
        # whether it returns or throws.
        @test occursin("(try GC.@preserve _rb_a1 RepliBuild.JITManager.invoke(", b)
        @test occursin(", _rb_a1.ptr) finally RepliBuild.CxxObjects.settle!(_rb_a1) end)", b)
        # By value: the same, and what the position took before still passes
        # (`array_arg` is told it is by value, and copies an object given).
        bv = body("sum_value")
        @test occursin("RepliBuild.JITManager.ByValue{NTuple{24, UInt8}}, true, v)", bv)
        @test !occursin("CxxObjects.byvalue(", bv)
        @test occursin(", false, v)", body("sum_moved"))
        @test occursin("array_arg(Vector{Vector{Pt}}, NTuple{24, UInt8}, _RB_ARR_22, ", body("count_points"))
        # A function C++ declares noexcept takes the thunk too: one body builds the array.
        @test occursin("RepliBuild.CxxArrays.array_arg(", body("quiet")) && occursin("JITManager.invoke(", body("quiet"))
        # A type the compiler refused is what it was.
        @test !occursin("CxxArrays", body("count_true")) && !occursin("CxxArrays", body("set_bits"))
    end

    @testset "a vector the function writes" begin
        @test sig("append") == ["v::Any, x::Integer"]
        b = body("append")
        @test occursin(r"_rb_o1 = RepliBuild\.CxxArrays\.array_inout\(Vector\{Int32\}, NTuple\{24, UInt8\}, _RB_ARR_8, Ptr\{[^\n]+\}, v\)", b)
        # Written back around the call, so only when it returned; ended in
        # the `finally`, so also when it threw.
        @test occursin("(try RepliBuild.CxxArrays.written!(_rb_o1, GC.@preserve _rb_o1 RepliBuild.JITManager.invoke(", b)
        @test occursin(", _rb_o1.ptr, Cint(x))) finally RepliBuild.CxxArrays.settle!(_rb_o1) end)", b)
        @test !occursin("array_arg", b) && !occursin("pointer_arg", b)
        # One read and one written in one call.
        sp = body("split")
        @test occursin("_rb_a1 = RepliBuild.CxxArrays.array_arg(Vector{Pt}, ", sp)
        @test occursin("_rb_o2 = RepliBuild.CxxArrays.array_inout(Vector{Vector{Pt}}, NTuple{24, UInt8}, _RB_ARR_22, ", sp)
        @test occursin("finally RepliBuild.CxxObjects.settle!(_rb_a1); RepliBuild.CxxArrays.settle!(_rb_o2) end)", sp)
        @test !occursin("distinct_outputs", sp)
        # Two written: one vector at both is refused before anything is
        # built, and both are written back.
        ex = body("exchange")
        @test startswith(lstrip(split(ex, '\n')[2]), "RepliBuild.CxxArrays.distinct_outputs(a, b)")
        @test occursin("RepliBuild.CxxArrays.written!(_rb_o2, RepliBuild.CxxArrays.written!(_rb_o1, GC.@preserve _rb_o1 _rb_o2 ", ex)
        # A pointer beside an array the function writes: the vector is the pointer's.
        @test sort!(sig("place")) == ["a::Any", "a::Union{Ptr{Cint}, Ref{Cint}, AbstractVector{Cint}}"]
        @test !any(m -> occursin("CxxArrays", m.match), eachmatch(r"\nfunction place\([^\n]*\n.*?\nend\n"s, code))
        # One that reads beside its twin that writes: the one that writes.
        @test sig("tally") == ["a::Any"]
        @test occursin("array_inout", body("tally")) && occursin("_ZN3vec5tallyERSt6vectorIiSaIiEE_thunk", body("tally"))
        @test !occursin("_ZN3vec5tallyERKSt6vectorIiSaIiEE", code)
    end

    @testset "a vector written and an object returned: the return is made first" begin
        # Inside the one `try`, the return becomes a Julia value (read and
        # ended, or held) before the vector is written back: a write-back
        # that raises then leaves no C++ object unended.
        @test returns("take_evens") == "Vector{Int32}"
        b = body("take_evens")
        @test occursin(r"return GC\.@preserve _rb_ret \(try RepliBuild\.CxxArrays\.written!\(_rb_o1, GC\.@preserve _rb_o1 \(RepliBuild\.JITManager\.invoke\([^\n]*\); RepliBuild\.CxxArrays\.take!\(Vector\{Int32\}, _RB_ARR_8, _rb_ret\)\)\) finally RepliBuild\.CxxArrays\.settle!\(_rb_o1\) end\)", b)
        @test !occursin("\n    return RepliBuild.CxxArrays.take!", b)
        @test occursin("; RepliBuild.CxxObjects.born!(_rb_ret))) finally RepliBuild.CxxArrays.settle!(_rb_o1) end)", body("take_evens_held"))
        # With nothing written the body is what it was: the call, then the return.
        @test occursin(r"GC\.@preserve _rb_ret RepliBuild\.JITManager\.invoke\([^\n]*\)\n\s*return RepliBuild\.CxxArrays\.take!\(Vector\{Int32\}, _RB_ARR_8, _rb_ret\)", body("iota"))
    end

    @testset "overloads" begin
        # What says nothing of which vector it is (bytes, an address, `Any[]`) calls
        # neither: a refusal each.
        refusals = filter(startswith("arg1::"), sig("kind_of"))
        @test count(contains("Ptr{Cvoid}"), refusals) == 1 && count(contains("AbstractVector{>:Union{"), refusals) == 1
        ks = sort!(filter(!in(refusals), sig("kind_of")))
        @test length(ks) == 2
        @test startswith(ks[1], "a::Union{AbstractVector{Cdouble}, ") && startswith(ks[2], "a::Union{AbstractVector{Int32}, ")
        # A pointer beside an array of the same elements: the vector is the pointer's.
        @test sort!(sig("pick")) == ["a::Any", "a::Union{Ptr{Cint}, Ref{Cint}, AbstractVector{Cint}}"]
        @test !any(m -> occursin("array_arg", m.match), eachmatch(r"\nfunction pick\([^\n]*\n.*?\nend\n"s, code))
    end

    @testset "returned by value: the vector, and the object" begin
        @test returns("iota") == "Vector{Int32}"
        b = body("iota")
        @test occursin("_rb_ret = RepliBuild.CxxObjects.slot(NTuple{24, UInt8}, _RB_OWN_8, LIBRARY_PATH)", b)
        @test occursin("return RepliBuild.CxxArrays.take!(Vector{Int32}, _RB_ARR_8, _rb_ret)", b)
        @test occursin("_thunk_inplace", b)
        h = body("iota_held")
        @test occursin("return RepliBuild.CxxObjects.born!(_rb_ret)", h) && !occursin("CxxArrays", h)
        @test occursin("iota(n::Integer) -> Vector{Int32}\n", code)
        @test occursin("- `Vector{Int32}`: a copy of the C++ array's elements.", code)
        # A function of the library named `more_held`: `more` gets no sibling.
        @test returns("more") == "Vector{Int32}"
        @test length(sig("more_held")) == 1 && !occursin("born!", body("more_held"))
        # What the compiler refused is held, as before, with no sibling.
        @test occursin("return RepliBuild.CxxObjects.born!(_rb_ret)", body("bits")) && isempty(sig("bits_held"))
        exports = code[first(findfirst("\nexport ", code)):end]
        @test occursin(r"\biota_held\b", exports) && !occursin(r"\bbits_held\b", exports)
    end

    @testset "returned by const reference: the vector, and the address" begin
        @test returns("vec_Poly_points") == "Vector{Pt}"
        @test occursin("return RepliBuild.CxxArrays.read(Vector{Pt}, _RB_ARR_31, ptr)", body("vec_Poly_points"))
        @test occursin("return RepliBuild.JITManager.invoke(", body("vec_Poly_points_ptr"))
        # Not const: the address, as before.
        @test length(sig("vec_Poly_points_writable")) == 1
        @test returns("vec_Poly_points_writable") == "" && !occursin("CxxArrays", body("vec_Poly_points_writable"))
        # A function of the library named `names_ptr`: `names` reads, and has no sibling.
        @test returns("names") == "Vector{Int32}" && occursin("is not offered as `names_ptr`", body("names"))
        @test length(sig("names_ptr")) == 1
    end

    @testset "the constants: one per array the text names, and its kind" begin
        ids = sort!(unique(parse.(Int, [m.captures[1] for m in eachmatch(r"\b_RB_ARR_(\d+)\b", code)])))
        @test ids == [5, 8, 22, 31]
        for id in ids
            @test occursin("\nconst _RB_ARR_$id = RepliBuild.CxxArrays.Shape(_RB_OWN_$id, 1, ", code)
            @test occursin("\nconst _RB_OWN_$id = RepliBuild.CxxObjects.Kind(", code)
        end
        # Defined before the first function that names one.
        @test first(findfirst("const _RB_ARR_8 = ", code)) < first(findfirst("\nfunction sum(", code))
    end

    @testset "with no answer from the compiler, the wrapper is what it was" begin
        # Metadata from before arrays were asked about, and a build whose
        # compiler described none: the same text, with no vector taken or read.
        asked = gen(own(nothing))
        for c in (gen(nothing), asked)
            @test !occursin("CxxArrays", c) && !occursin("_RB_ARR_", c)
            @test !occursin("iota_held", c) && !occursin("vec_Poly_points_ptr", c)
        end
        @test occursin("\nfunction sum(v::Any)\n", asked) && occursin("\nfunction iota(n::Integer)\n", asked)
        @test occursin("return RepliBuild.CxxObjects.born!(_rb_ret)", match(r"\nfunction iota\([^\n]*\n(.*?)\nend\n"s, asked).captures[1])
        # Only the functions with an array differ between the two wrappers.
        methods_of(text) = (d = Dict{String,Set{String}}();
                            for m in eachmatch(r"\nfunction (\w+)\([^\n]*\n.*?\nend\n"s, text)
                                push!(get!(() -> Set{String}(), d, String(m.captures[1])), String(m.match))
                            end; d)
        # (`dispatch_tier` is the table of every function's tier: it lists the new siblings.)
        changed(a, b) = (da = methods_of(a); db = methods_of(b);
                         Set(n for n in union(keys(da), keys(db)) if n != "dispatch_tier" && get(da, n, nothing) != get(db, n, nothing)))
        @test changed(code, asked) == Set(["sum", "sum_value", "sum_moved", "mean", "count_points", "kind_of", "quiet",
                                           "iota", "iota_held", "more", "vec_Poly_points", "vec_Poly_points_ptr", "names",
                                           "vec_Poly_points_writable",      # its pointer says what it points at
                                           "append", "refill", "exchange", "split", "tally",
                                           "take_evens", "take_evens_held"])
        # ...and with no answer an out-parameter is the pointer position it was.
        @test occursin("pointer_arg", match(r"\nfunction append\([^\n]*\n(.*?)\nend\n"s, asked).captures[1])
    end

    @testset "negative check: the plan neutered is the old wrapper" begin
        @eval _VC_W _array_plan(::AbstractString, own_arrays, structs; kw...) = nothing
        try
            res = redirect_stdout(devnull) do
                Base.invokelatest(_VC_W.generate_introspective_module_cpp, cfg, lib, meta(own(arrays)), "Vec",
                                  _VC_W.create_type_registry(cfg), true)
            end
            neutered = res isa Tuple ? String(first(res)) : String(res)
            @test !occursin("CxxArrays", neutered) && !occursin("iota_held", neutered)
            @test occursin("\nfunction sum(v::Any)\n", neutered)
        finally
            src = read(joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", "GeneratorCpp.jl"), String)
            m = match(r"\nfunction _array_plan\(.*?\n            data_symbol = String\(get\(a, \"data_symbol\", \"\"\)\)\)\nend\n"s, src)
            Base.include_string(_VC_W, String(m.match))
        end
        @test Base.invokelatest(_VC_W._array_plan, "const $_VC_INT&", arrays, _VC_STRUCTS) isa NamedTuple
    end

    @testset "negative check: without the overload rule, two methods take one vector" begin
        @eval _VC_W _array_overload_positions(functions, ccall_param_type, vector_at) = Dict{String,Set{Int}}()
        try
            res = redirect_stdout(devnull) do
                Base.invokelatest(_VC_W.generate_introspective_module_cpp, cfg, lib, meta(own(arrays)), "Vec",
                                  _VC_W.create_type_registry(cfg), true)
            end
            loose = res isa Tuple ? String(first(res)) : String(res)
            picks = [String(m.captures[1]) for m in eachmatch(r"\nfunction pick\(([^\n]*)\)\n", loose)]
            # Both would take a `Vector{Cint}`: an ambiguity the rule is there to prevent.
            @test count(s -> occursin("AbstractVector{Cint}", s) || occursin("AbstractVector{Int32}", s), picks) == 2
        finally
            src = read(joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", "GeneratorCpp.jl"), String)
            m = match(r"\nfunction _array_overload_positions\(.*?\n    return out\nend\n"s, src)
            Base.include_string(_VC_W, String(m.match))
        end
        picks = Any[f for f in fns if f["name"] == "pick"]
        @test !isempty(Base.invokelatest(_VC_W._array_overload_positions, picks, (j, c) -> j,
                                         (c, ct) -> ("AbstractVector{Int32}", ct == "Ptr{Cint}" ? "pointer" : "an array")))
    end

    @testset "negative check: without the twin rule, the one that reads is what is kept" begin
        @eval _VC_W _array_const_shadowed(functions, writes, reads) = Set{String}()
        try
            res = redirect_stdout(devnull) do
                Base.invokelatest(_VC_W.generate_introspective_module_cpp, cfg, lib, meta(own(arrays)), "Vec",
                                  _VC_W.create_type_registry(cfg), true)
            end
            loose = res isa Tuple ? String(first(res)) : String(res)
            kept = match(r"\nfunction tally\([^\n]*\n(.*?)\nend\n"s, loose).captures[1]
            # The dedup keeps the last of the two, which reads: a Julia vector
            # would reach a function that writes nothing back.
            @test length(collect(eachmatch(r"\nfunction tally\(", loose))) == 1
            @test !occursin("array_inout", kept) && occursin("_ZN3vec5tallyERKSt6vectorIiSaIiEE_thunk", kept)
        finally
            src = read(joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", "GeneratorCpp.jl"), String)
            m = match(r"\nfunction _array_const_shadowed\(.*?\n    return out\nend\n"s, src)
            Base.include_string(_VC_W, String(m.match))
        end
        twins = Any[f for f in fns if f["name"] == "tally"]
        @test Base.invokelatest(_VC_W._array_const_shadowed, twins, c -> endswith(c, ">&") && !startswith(c, "const"),
                                c -> startswith(c, "const")) == Set(["_ZN3vec5tallyERKSt6vectorIiSaIiEE"])
    end
end
