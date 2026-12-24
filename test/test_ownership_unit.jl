# test_ownership_unit.jl — what the build asks the compiler about a C++ type
# that crosses by value and that C++ will not copy bytewise.
#
# A `std::vector`, a `std::unique_ptr`, a class with a destructor: whether one
# must be ENDED and whether it can be COPIED are the compiler's answers, never
# the shape's. The build writes one line per such type into a generated unit
# (`OwnershipUnit`), reads the answers off the unit's IR, and files them in the
# metadata's `ownership` under the key both generator paths ask with
# (`FunctionGen.owned_key`).
#
# Here, without a compiler: which types have a key, on each calling
# convention; how a type is named (a function's return through `decltype`, a
# parameter by its demangled spelling); the unit's text, one row a line; the
# facts read off IR lines; and the rows a check refuses.
#
# test_ownership_unit_live.jl builds a library and calls what the unit defines.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const _OU = RepliBuild.OwnershipUnit
const _OU_FG = RepliBuild.JLCSIRGenerator.FunctionGen

# A library's tables, as the extraction writes them: one class with a
# destructor and a layout, one container, one type with no layout that passes
# by reference, and one plain record.
function _ou_tables()
    structs = Dict{String,Any}(
        "Tracked" => Dict{String,Any}("kind" => "class", "byte_size" => "0x8", "scope" => "own",
            "decl_files" => ["/src/own.hpp"],
            "members" => [Dict{String,Any}("name" => "box_", "c_type" => "int*", "offset" => 0, "size" => 8)]),
        "Shape" => Dict{String,Any}("kind" => "class", "byte_size" => "0x18", "scope" => "own",
            "decl_files" => ["/src/own.hpp"],
            "members" => [Dict{String,Any}("name" => "a", "c_type" => "long", "offset" => 0, "size" => 8),
                          Dict{String,Any}("name" => "b", "c_type" => "long", "offset" => 8, "size" => 8),
                          Dict{String,Any}("name" => "c", "c_type" => "long", "offset" => 16, "size" => 8)]),
        "Plain" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x10", "scope" => "own",
            "decl_files" => ["/src/own.hpp"],
            "members" => [Dict{String,Any}("name" => "a", "c_type" => "int", "offset" => 0, "size" => 4),
                          Dict{String,Any}("name" => "b", "c_type" => "double", "offset" => 8, "size" => 8)]))
    vec = "vector<int, std::allocator<int> >"
    fn = "function<int (int)>"
    record_abi = Dict{String,Any}(
        "Tracked" => Dict{String,Any}("byte_size" => "0x8", "pass" => "reference", "empty" => false),
        "Shape" => Dict{String,Any}("byte_size" => "0x18", "pass" => "value", "empty" => false,
            "methods" => [Dict{String,Any}("symbol" => "_ZNK3own5Shape6pointsEi"),
                          Dict{String,Any}("symbol" => "_ZNK3own5Shape7trackedEi"),
                          Dict{String,Any}("symbol" => "_ZNK3own5Shape4takeESt6vectorIiSaIiEE"),
                          Dict{String,Any}("symbol" => "_ZNK3own5Shape5chainB5cxx11Ei")]),
        "Plain" => Dict{String,Any}("byte_size" => "0x10", "pass" => "value", "empty" => false),
        vec => Dict{String,Any}("byte_size" => "0x18", "pass" => "reference", "empty" => false),
        fn => Dict{String,Any}("byte_size" => "0x20", "pass" => "reference", "empty" => false))
    return (structs, record_abi, vec, fn)
end

_ou_fn(mangled, demangled, ret; params = Any[], extra...) = merge(
    Dict{String,Any}("mangled" => mangled, "demangled" => demangled,
                     "return_type" => Dict{String,Any}("c_type" => ret), "parameters" => params),
    Dict{String,Any}(string(k) => v for (k, v) in extra))
_ou_this() = Dict{String,Any}("name" => "this", "c_type" => "Shape*")

@testset "which types have a key, on every convention" begin
    (structs, abi, vec, fn) = _ou_tables()
    checked = 0
    for conv in (:sysv, :win64, :aapcs64), ret in (false, true)
        key(t) = _OU_FG.owned_key(t, structs, abi; abi = conv, ret)
        # A class with a destructor and a layout: its table entry.
        @test key("Tracked") == "Tracked"
        @test key("const Tracked") == "Tracked"
        @test key("own::Tracked") == "Tracked"
        # A container, which has no layout here: its spelling.
        @test key(vec) == vec
        @test key("const " * vec) == vec
        # No layout and passed by reference: its spelling.
        @test key(fn) == fn
        # Not by value, or nothing C++ refuses to copy bytewise.
        for t in ("Tracked*", "Tracked&", "const " * vec * "&", vec * "*", "Plain", "Shape", "int", "double",
                  "void", "", "char*")
            @test (conv, ret, t, key(t)) == (conv, ret, t, nothing)
        end
        checked += 1
    end
    @test checked == 6
    # A pointer INSIDE the template arguments is not the type's own.
    abi["vector<own::Tracked *, std::allocator<own::Tracked *> >"] =
        Dict{String,Any}("byte_size" => "0x18", "pass" => "reference", "empty" => false)
    @test _OU_FG.owned_key("vector<own::Tracked *, std::allocator<own::Tracked *> >", structs, abi) ==
          "vector<own::Tracked *, std::allocator<own::Tracked *> >"
end

@testset "a function with no class in front of its name" begin
    @test _OU.function_spelling("iota(int)") == (name = "iota", parameters = ["int"])
    @test _OU.function_spelling("operator*(btMatrix3x3 const&, btMatrix3x3 const&)") ==
          (name = "operator*", parameters = ["btMatrix3x3 const&", "btMatrix3x3 const&"])
    @test _OU.function_spelling("make()") == (name = "make", parameters = String[])
    @test _OU.function_spelling("pick(std::vector<int, std::allocator<int> >, int)") ==
          (name = "pick", parameters = ["std::vector<int, std::allocator<int> >", "int"])
    # A scope is `_method_spelling`'s; a return type in front is a template.
    @test _OU.function_spelling("own::iota(int)") === nothing
    @test _OU.function_spelling("std::vector<int> make<int>(int)") === nothing
    @test _OU.function_spelling("int twice<int>(int)") === nothing
    @test _OU.function_spelling("log(char const*, ...)") === nothing
    @test _OU.function_spelling("not a function") === nothing
end

@testset "how each type is named" begin
    (structs, abi, vec, fn) = _ou_tables()
    functions = Any[
        # A member whose class a header declares: the return through decltype.
        _ou_fn("_ZNK3own5Shape6pointsEi", "own::Shape::points(int) const", vec;
               params = Any[_ou_this(), Dict{String,Any}("name" => "n", "c_type" => "int")]),
        _ou_fn("_ZNK3own5Shape7trackedEi", "own::Shape::tracked(int) const", "Tracked";
               params = Any[_ou_this(), Dict{String,Any}("name" => "v", "c_type" => "int")]),
        # A by-value parameter: its own demangled spelling.
        _ou_fn("_ZNK3own5Shape4takeESt6vectorIiSaIiEE",
               "own::Shape::take(std::vector<int, std::allocator<int> >) const", "long";
               params = Any[_ou_this(), Dict{String,Any}("name" => "v", "c_type" => vec)]),
        # A function in a namespace, which no class declares.
        _ou_fn("_ZN3own4iotaEi", "own::iota(int)", vec;
               params = Any[Dict{String,Any}("name" => "n", "c_type" => "int")]),
        # One with no scope at all.
        _ou_fn("_Z4makev", "make()", "Tracked"),
        # A type only a parameter names.
        _ou_fn("_ZN3own5applyESt8functionIFiiEE", "own::apply(std::function<int (int)>)", "int";
               params = Any[Dict{String,Any}("name" => "f", "c_type" => fn)]),
        # Not asked about: plain data, a reference, a pure virtual row.
        _ou_fn("_ZNK3own5Shape5plainEv", "own::Shape::plain() const", "Plain"; params = Any[_ou_this()]),
        _ou_fn("_ZN3own3sumERKSt6vectorIiSaIiEE", "own::sum(std::vector<int, std::allocator<int> > const&)", "long";
               params = Any[Dict{String,Any}("name" => "v", "c_type" => "const " * vec * "&")]),
        _ou_fn("_ZNK3own5Shape4pureEv", "own::Shape::pure() const", vec; params = Any[_ou_this()], vtable_only = true),
    ]
    p = _OU.plan(functions, structs, abi; demangle = _ -> nothing)
    rows = p["candidates"]
    @test isempty(p["skipped"])
    @test sort!(unique(String[r["key"] for r in rows])) == sort!(["Tracked", vec, fn])
    @test [Int(r["id"]) for r in rows] == collect(0:length(rows)-1)
    of(key) = [r for r in rows if r["key"] == key]

    # The container: the member's return first, then the parameter's own
    # spelling, then the namespace function's return.
    v = of(vec)
    @test length(v) == 3
    @test v[1]["expr"] == "decltype(replibuild_force::own_args<int>::mc(&own::Shape::points))"
    @test v[1]["headers"] == ["/src/own.hpp"]
    @test v[1]["ret"] == true
    @test v[2]["expr"] == "std::vector<int, std::allocator<int> >"
    @test v[2]["ret"] == false
    @test occursin("parameter 1 of _ZNK3own5Shape4take", v[2]["from"])
    @test v[3]["expr"] == "decltype(replibuild_force::own_args<int>::m(&own::iota))"
    @test isempty(v[3]["headers"])
    @test all(r -> r["bytes"] == 24, v)

    t = of("Tracked")
    @test length(t) == 3
    @test t[1]["expr"] == "decltype(replibuild_force::own_args<int>::mc(&own::Shape::tracked))"
    @test t[2]["expr"] == "decltype(replibuild_force::own_args<>::m(&::make))"
    # Last, its own name under the scope its definition was read in, with its own header.
    @test t[3]["expr"] == "own::Tracked" && t[3]["from"] == "its own name" && t[3]["rank"] == _OU.OWN_NAME_RANK
    @test t[3]["headers"] == ["/src/own.hpp"]
    @test all(r -> r["bytes"] == 8, t)

    f = of(fn)
    @test length(f) == 1
    @test f[1]["expr"] == "std::function<int (int)>"
    @test f[1]["bytes"] == 32

    # No more candidates than the cap, however many functions return a type,
    # beside its own name: a `vector<…>` whose scope is not on record is
    # written `std::` and its name (it may be an array, `plan`).
    many = Any[_ou_fn("_ZN3own1f$(i)Ev", "own::f$(i)()", vec) for i in 1:9]
    @test length(_OU.plan(many, structs, abi)["candidates"]) == _OU.MAX_CANDIDATES + 1
    # The same plan whatever order the functions come in.
    @test _OU.plan(reverse(functions), structs, abi; demangle = _ -> nothing) == p
end

# A class template's instance the recipe's `[types] templates` made is declared,
# by the DWARF, in the generated templates unit and in no header: with no
# header on its lines, nothing compiled, and every function returning one by
# value gave back a copy of its bytes nothing ended (nlohmann's `basic_json`,
# 2026-12-12). Its lines take the recipe's `[types] template_headers`.
@testset "an instance [types] templates made is named under template_headers" begin
    key = "Named<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > >"
    tu = "/proj/.replibuild_cache/replibuild_templates.cpp"
    structs = Dict{String,Any}(
        key => Dict{String,Any}("kind" => "class", "byte_size" => "0x20", "scope" => "mini", "decl_files" => [tu],
            "members" => [Dict{String,Any}("name" => "name_", "c_type" => "basic_string<char>", "offset" => 0, "size" => 32)]))
    mk = "_ZN4mini5NamedINSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEEE4makeERKS6_"
    abi = Dict{String,Any}(key => Dict{String,Any}("byte_size" => "0x20", "pass" => "reference", "empty" => false,
                                                   "methods" => [Dict{String,Any}("symbol" => mk)]))
    functions = Any[_ou_fn(mk, "mini::Named<std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > >::make(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > const&)",
                           key; params = Any[Dict{String,Any}("name" => "n", "c_type" => "const basic_string<char>&")])]
    # The project's headers on the lines (the standard ones, `std_headers`, aside).
    hs(p) = sort!(unique(String[h for r in p["candidates"] if r["key"] == key for h in r["headers"] if !startswith(h, "<")]))
    p = _OU.plan(functions, structs, abi; demangle = _ -> nothing, template_headers = ["named.hpp", "other.hpp"])
    rows = [r for r in p["candidates"] if r["key"] == key]
    @test length(rows) == 2
    @test all(r -> issubset(["named.hpp", "other.hpp"], r["headers"]), rows)
    @test rows[end]["expr"] == "mini::$key" && rows[end]["from"] == "its own name"
    # Without the key, or for a record a header declares, as before.
    @test isempty(hs(_OU.plan(functions, structs, abi; demangle = _ -> nothing)))
    structs[key]["decl_files"] = ["/src/named.hpp"]
    @test hs(_OU.plan(functions, structs, abi; demangle = _ -> nothing, template_headers = ["named.hpp"])) ==
          ["/src/named.hpp"]
    @test _OU._record_headers(["/src/a.hpp", tu], ["t.hpp"]) == ["t.hpp", "/src/a.hpp"]
    @test _OU._record_headers(["/src/a.hpp"], ["t.hpp"]) == ["/src/a.hpp"]
    @test _OU._record_headers([tu], String[]) == String[]
    # The build passes the recipe's list.
    src = compiler_source()
    @test occursin("strings = strings,\n                         template_headers = String[String(h) for h in config.types.template_headers])", src)
end

@testset "a record's members defined in another header, and a row that reaches nothing defined" begin
    # yaml-cpp: `YAML::Node` declared in node/node.h, its destructor defined,
    # inline, in node/impl.h (`member_definition_files`). The row includes
    # both, the declaring header first, through the forced unit's function.
    node = Dict{String,Any}("decl_files" => ["/y/node/node.h"], "member_definition_files" => ["/y/node/impl.h"])
    @test _OU._record_headers(node, String[]) == ["/y/node/node.h", "/y/node/impl.h"] ==
          RepliBuild.Compiler._record_unit_headers(node)
    # The decl_files form is the same answer for a record without the key.
    @test _OU._record_headers(Dict{String,Any}("decl_files" => ["/src/a.hpp"]), ["t.hpp"]) ==
          _OU._record_headers(["/src/a.hpp"], ["t.hpp"])

    # Where no unit of the library defines a member, the DWARF cannot say
    # where it is, and the row's functions call it: the row is refused alone,
    # before the relink, naming the symbol. The other rows stay.
    ir = tempname() * ".ll"
    write(ir, """
    define void @replibuild_own_end_1(ptr %p) {
      call void @_ZN2ih6GadgetD1Ev(ptr %p)
      ret void
    }
    define i32 @replibuild_own_copy_1(ptr %d, ptr %s) {
      call void @_ZN2ih6GadgetC1ERKS0_(ptr %d, ptr %s)
      ret i32 0
    }
    define i32 @replibuild_own_move_1(ptr %d, ptr %s) {
      ret i32 2
    }
    define void @replibuild_own_end_2(ptr %p) {
      call void @_ZN2ih6WidgetD2Ev(ptr %p)
      ret void
    }
    define i32 @replibuild_own_copy_2(ptr %d, ptr %s) {
      ret i32 0
    }
    define i32 @replibuild_own_move_2(ptr %d, ptr %s) {
      ret i32 0
    }
    define linkonce_odr void @_ZN2ih6WidgetD2Ev(ptr %p) {
      call void @_ZdlPv(ptr %p)
      ret void
    }
    declare void @_ZN2ih6GadgetD1Ev(ptr)
    declare void @_ZN2ih6GadgetC1ERKS0_(ptr, ptr)
    declare void @_ZdlPv(ptr)
    """)
    reach = RepliBuild.Compiler._unit_reach(RepliBuild.Compiler._ir_symbol_graph(ir), Set(["_ZdlPv"]))
    rm(ir; force = true)
    gadget = Dict{String,Any}("id" => 1, "key" => "Gadget")
    widget = Dict{String,Any}("id" => 2, "key" => "Widget")
    why = _OU.unreached(reach, gadget)
    @test why !== nothing && occursin("need `ih::Gadget::~Gadget()`, which nothing the library loads with defines", why)
    @test occursin("name that header (the library's umbrella header) in [wrap] shim_headers", why)
    @test _OU.unreached(reach, widget) === nothing
    # The build hands the unit what the library provides and the late headers.
    src = compiler_source()
    @test occursin("Own.generate_beside_members(config, sources_before, asked; provides = own_provides,", src)
end

@testset "a type's own name, where no function is declared" begin
    (structs, abi, vec, fn) = _ou_tables()
    # The scope a record's facts carry is the one its definition was read in.
    abi[vec]["scope"] = "std"
    lst = "list<int, std::allocator<int> >"
    wide = "basic_string<wchar_t, std::char_traits<wchar_t>, std::allocator<wchar_t> >"
    abi[lst] = Dict{String,Any}("byte_size" => "0x18", "pass" => "reference", "empty" => false, "scope" => "std")
    abi[wide] = Dict{String,Any}("byte_size" => "0x20", "pass" => "reference", "empty" => false, "scope" => "std::__cxx11")
    @test _OU.own_name(vec, vec, structs, abi) == ("std::vector<int, std::allocator<int> >", true)
    @test _OU.own_name(wide, "const " * wide, structs, abi) ==
          ("std::__cxx11::basic_string<wchar_t, std::char_traits<wchar_t>, std::allocator<wchar_t> >", true)
    # A library record: its definition's scope, and it is the project's.
    @test _OU.own_name("Tracked", "Tracked", structs, abi) == ("own::Tracked", false)
    structs["Top"] = Dict{String,Any}("kind" => "struct", "byte_size" => "0x8", "scope" => "")
    @test _OU.own_name("Top", "Top", structs, abi) == ("Top", false)
    # No scope known, two scopes, two layouts, or a name no unit can write: nothing.
    @test _OU.own_name(fn, fn, structs, abi) === nothing
    abi["Twice"] = Dict{String,Any}("byte_size" => "0x8", "pass" => "reference", "empty" => false, "scope_ambiguous" => true)
    @test _OU.own_name("Twice", "Twice", structs, abi) === nothing
    abi["Clash"] = Dict{String,Any}("byte_size" => "0x8", "pass" => "reference", "empty" => false, "scope" => "a", "conflict" => true)
    @test _OU.own_name("Clash", "Clash", structs, abi) === nothing
    structs["Both"] = Dict{String,Any}("kind" => "struct", "byte_size" => "0x8", "scope" => "a", "conflict" => true)
    @test _OU.own_name("Both", "Both", structs, abi) === nothing
    for bad in ("(lambda at /src/x.cpp:3:5)", "function<void ((anonymous namespace)::T)>")
        abi[bad] = Dict{String,Any}("byte_size" => "0x8", "pass" => "reference", "empty" => false, "scope" => "std")
        @test _OU.own_name(bad, bad, structs, abi) === nothing
    end

    # The standard headers a spelling's names are declared in.
    @test _OU.std_headers("std::vector<int, std::allocator<int> >") == ["<memory>", "<vector>"]
    @test _OU.std_headers("std::map<int, std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >, " *
                          "std::less<int>, std::allocator<std::pair<const int, int> > >") ==
          ["<functional>", "<map>", "<memory>", "<string>", "<utility>"]
    @test _OU.std_headers("std::filesystem::path") == ["<filesystem>"]
    @test _OU.std_headers("std::__1::unique_ptr<own::Tracked, std::__1::default_delete<own::Tracked> >") == ["<memory>"]
    @test _OU.std_headers("std::optional<std::chrono::duration<long, std::ratio<1L, 1000L> > >") ==
          ["<chrono>", "<optional>", "<ratio>"]
    @test isempty(_OU.std_headers("own::Tracked")) && isempty(_OU.std_headers("mystd::vector<int>"))
    @test isempty(_OU.std_headers("std::not_a_standard_name<int>"))      # no header: the compile says so

    # A library whose functions no header declares: the return's line cannot
    # compile, and the type's own name is there beside it.
    free = Any[_ou_fn("_Z4makei", "make(int)", lst), _ou_fn("_Z4widev", "wide()", wide)]
    p = _OU.plan(free, structs, abi)
    rows = [r for r in p["candidates"] if r["key"] == lst]
    @test [r["expr"] for r in rows] == ["decltype(replibuild_force::own_args<int>::m(&::make))",
                                        "std::list<int, std::allocator<int> >"]
    # (`<list>` has the allocator its name spells: a container's row leaves `<memory>` out.)
    @test rows[2]["headers"] == ["<list>"] && rows[2]["ret"] == true && rows[2]["bytes"] == 24
    @test [r["headers"] for r in p["candidates"] if r["key"] == wide][end] == ["<memory>", "<string>"]
    # It is kept beside the cap, however many functions return the type.
    many = Any[_ou_fn("_ZN3own1f$(i)Ev", "own::f$(i)()", vec) for i in 1:9]
    q = _OU.plan(many, structs, abi)["candidates"]
    @test length(q) == _OU.MAX_CANDIDATES + 1
    @test q[end]["expr"] == "std::vector<int, std::allocator<int> >" && q[end]["rank"] == _OU.OWN_NAME_RANK
    # A type only a function template returns had no line at all: now it has its name.
    tmpl = Any[_ou_fn("_ZN3own4makeIiEESt4listIT_SaIS2_EEi", "std::list<int> own::make<int>(int)", lst)]
    q = _OU.plan(tmpl, structs, abi)
    @test isempty(q["skipped"]) && [r["expr"] for r in q["candidates"]] == ["std::list<int, std::allocator<int> >"]
    # A parameter written by name gets its standard headers too.
    take = Any[_ou_fn("_Z4takeSt6vectorIiSaIiEE", "take(std::vector<int, std::allocator<int> >)", "long";
                      params = Any[Dict{String,Any}("name" => "v", "c_type" => vec)])]
    q = _OU.plan(take, structs, Dict{String,Any}(vec => Dict{String,Any}("byte_size" => "0x18", "pass" => "reference", "empty" => false)))
    # (A container's own header defines the allocator its name spells: an
    # array's line leaves <memory> out, `plan`.)
    @test [(r["expr"], r["headers"]) for r in q["candidates"]] == [("std::vector<int, std::allocator<int> >", ["<vector>"])]
    # The project's records a template argument names bring their header.
    vt = "vector<own::Tracked, std::allocator<own::Tracked> >"
    abi[vt] = Dict{String,Any}("byte_size" => "0x18", "pass" => "reference", "empty" => false, "scope" => "std")
    q = _OU.plan(Any[_ou_fn("_Z3allv", "all()", vt)], structs, abi)["candidates"]
    @test q[end]["expr"] == "std::vector<own::Tracked, std::allocator<own::Tracked> >"
    @test q[end]["headers"] == ["/src/own.hpp", "<vector>"]

    # A parameter written by name needs the header of the project's record it
    # names too: nothing else brings it in when no class declares the function.
    up = "unique_ptr<own::Tracked, std::default_delete<own::Tracked> >"
    abi[up] = Dict{String,Any}("byte_size" => "0x8", "pass" => "reference", "empty" => false, "scope" => "std")
    adopt = Any[_ou_fn("_Z5adoptSt10unique_ptrIN3own7TrackedESt14default_deleteIS1_EE",
                       "adopt(std::unique_ptr<own::Tracked, std::default_delete<own::Tracked> >)", "int";
                       params = Any[Dict{String,Any}("name" => "t", "c_type" => up)])]
    q = _OU.plan(adopt, structs, abi)["candidates"]
    # The parameter's spelling and the type's own name are one expression: one
    # line, with the headers of both ways.
    @test length(q) == 1
    @test q[1]["expr"] == "std::unique_ptr<own::Tracked, std::default_delete<own::Tracked> >"
    @test q[1]["headers"] == ["/src/own.hpp", "<memory>"]
    @test occursin("parameter 1 of", q[1]["from"])
    # ...and with no scope known for the type, the parameter's line alone still has them.
    delete!(abi[up], "scope")
    q = _OU.plan(adopt, structs, abi)["candidates"]
    @test length(q) == 1 && q[1]["headers"] == ["/src/own.hpp", "<memory>"]

    # The facts of one name read in two scopes carry no scope.
    C = RepliBuild.Compiler
    facts = Dict{String,Dict{String,Any}}()
    entry(scope) = Dict{String,Any}("byte_size" => "0x8", "pass" => "reference", "empty" => false, "scope" => scope)
    C._merge_record_facts!(facts, "T", entry("a"))
    C._merge_record_facts!(facts, "T", entry("a"))
    @test facts["T"]["scope"] == "a" && !haskey(facts["T"], "scope_ambiguous") && !haskey(facts["T"], "conflict")
    C._merge_record_facts!(facts, "T", entry("b"))
    @test !haskey(facts["T"], "scope") && facts["T"]["scope_ambiguous"] == true && !haskey(facts["T"], "conflict")
    C._merge_record_facts!(facts, "T", entry("a"))
    @test !haskey(facts["T"], "scope")                      # once ambiguous, it stays so
    # A definition whose scope the tree did not settle is no evidence for the other's.
    C._merge_record_facts!(facts, "U", entry("a"))
    C._merge_record_facts!(facts, "U", delete!(entry("a"), "scope"))
    @test !haskey(facts["U"], "scope") && facts["U"]["scope_ambiguous"] == true
end

@testset "what a line cannot name is said, never guessed" begin
    (structs, abi, vec, _) = _ou_tables()
    lst = "list<int, std::allocator<int> >"
    abi[lst] = Dict{String,Any}("byte_size" => "0x18", "pass" => "reference", "empty" => false)

    # An ABI tag is part of the symbol, not of the name a unit writes.
    tagged = Any[_ou_fn("_ZNK3own5Shape5chainB5cxx11Ei", "own::Shape::chain[abi:cxx11](int) const", lst;
                        params = Any[_ou_this(), Dict{String,Any}("name" => "n", "c_type" => "int")])]
    p = _OU.plan(tagged, structs, abi)
    @test length(p["candidates"]) == 1
    @test p["candidates"][1]["expr"] == "decltype(replibuild_force::own_args<int>::mc(&own::Shape::chain))"

    # A function template's return cannot be named this way, and neither can a
    # default-argument entry point, whose name is the member's with fewer
    # parameters than any overload takes.
    for f in (_ou_fn("_ZN3own4makeIiEESt4listIT_SaIS2_EEi", "std::list<int> own::make<int>(int)", lst),
              _ou_fn("_ZN18replibuild_default2d0EPN3own5ShapeE", "own::Shape::chain()", lst;
                     params = Any[_ou_this()], default_arguments = Dict{String,Any}("of" => "x", "omitted" => 1)))
        q = _OU.plan(Any[f], structs, abi)
        @test isempty(q["candidates"])
        @test length(q["skipped"]) == 1
        @test q["skipped"][1]["key"] == lst
        @test occursin("no function the unit can name returns it", q["skipped"][1]["reason"])
    end
    # Named by another function, it is not skipped.
    both = vcat(tagged, Any[_ou_fn("_ZN3own4makeIiEESt4listIT_SaIS2_EEi", "std::list<int> own::make<int>(int)", lst)])
    @test isempty(_OU.plan(both, structs, abi)["skipped"])

    # A parameter the demangled list does not line up with, or cannot spell.
    for (dm, why) in (("own::Shape::take(std::list<int, std::allocator<int> >, int) const", "cannot be written"),
                      ("own::Shape::take((anonymous namespace)::V) const", "cannot be written"))
        f = _ou_fn("_ZNK3own5Shape4takeX", dm, "long"; params = Any[_ou_this(), Dict{String,Any}("name" => "v", "c_type" => lst)])
        q = _OU.plan(Any[f], structs, abi)
        @test isempty(q["candidates"])
        @test occursin(why, q["skipped"][1]["reason"])
        # A `vector<…>` there still has a line: `std::` and its name, which the compile judges.
        g = _ou_fn("_ZNK3own5Shape4takeX", dm, "long"; params = Any[_ou_this(), Dict{String,Any}("name" => "v", "c_type" => vec)])
        q = _OU.plan(Any[g], structs, abi)
        @test isempty(q["skipped"]) && [r["expr"] for r in q["candidates"]] == ["std::vector<int, std::allocator<int> >"]
    end
end

@testset "the unit: one row a line" begin
    rows = Any[Dict{String,Any}("id" => 0, "expr" => "decltype(replibuild_force::own_args<int>::mc(&own::Shape::points))",
                               "from" => "_ZNK3own5Shape6pointsEi returns it"),
               Dict{String,Any}("id" => 4, "expr" => "std::map<int, int, std::less<int>, std::allocator<std::pair<int const, int> > >",
                               "from" => "parameter 1 of _Z1f\nwith a break\\")]
    text = _OU.unit_text(["own.hpp", "<vector>"], rows)
    lines = split(text, '\n')
    @test "#include \"own.hpp\"" in lines
    @test "#include <vector>" in lines
    ids = _OU.row_of_line(text)
    @test sort!(collect(values(ids))) == [0, 4]
    for (line, id) in ids
        @test startswith(lines[line], "RB_OWN_ROW($id, ")
        # Nothing of a row runs onto a second line, and none ends in a
        # backslash, which would splice the next line into its comment.
        @test !endswith(lines[line], "\\")
    end
    @test count(l -> startswith(l, "RB_OWN_ROW("), lines) == 2
    # The helper templates live where the extraction already keeps them out
    # of the library's records and functions.
    @test occursin("namespace replibuild_force {", text)
    @test !occursin("namespace replibuild_own", text)
    # The functions a wrapper calls are named by row.
    @test occursin("replibuild_own_end_##n", text)
    @test _OU.helper("end", 4) == "replibuild_own_end_4"
    @test _OU.helper("copy", 4) == "replibuild_own_copy_4"
    @test _OU.helper("move", 4) == "replibuild_own_move_4"
    # No row, no rows.
    @test isempty(_OU.row_of_line(_OU.unit_text(["own.hpp"], Any[])))
end

# IR as clang writes it for a row: the instantiation whose name states the
# facts, and the three functions.
function _ou_ir(dir, rows; drop = String[])
    path = joinpath(dir, "own.ll")
    open(path, "w") do io
        println(io, "target triple = \"x86_64-pc-linux-gnu\"")
        for (id, size, align, flags, letter, quoted) in rows
            name = "_ZN16replibuild_force9own_factsIL$(letter)$(id)EL$(letter)$(size)EL$(letter)$(align)EL$(letter)$(flags)EEEvv"
            println(io, "define weak_odr dso_local void @", quoted ? "\"$name\"" : name, "() #0 comdat {")
            println(io, "  ret void\n}")
            for k in ("end", "copy", "move")
                h = _OU.helper(k, id)
                h in drop && continue
                println(io, "define dso_local ", k == "end" ? "void" : "i32", " @$h(ptr noundef %0) #1 {")
                println(io, "  ret ", k == "end" ? "void" : "i32 0", "\n}")
            end
        end
        println(io, "declare void @_ZdlPv(ptr noundef) #2")
    end
    return path
end

@testset "the compiler's answers, read off the unit's IR" begin
    mktempdir() do dir
        ir = _ou_ir(dir, [(0, 24, 8, 7, 'y', false), (3, 8, 8, 5, 'm', false), (12, 16, 4, 6, 'y', true)])
        f = _OU.facts(ir)
        @test sort!(collect(keys(f))) == [0, 3, 12]
        @test f[0] == (size = 24, align = 8, flags = 7)
        @test f[3] == (size = 8, align = 8, flags = 5)      # `unsigned long` on another target
        @test f[12] == (size = 16, align = 4, flags = 6)    # a quoted name
        @test isempty(_OU.facts(joinpath(dir, "absent.ll")))
        # What the flags say.
        @test (7 & _OU.ENDS) != 0 && (7 & _OU.COPYABLE) != 0 && (7 & _OU.MOVABLE) != 0 && (7 & _OU.BITWISE) == 0
        @test (5 & _OU.COPYABLE) == 0
        @test (6 & _OU.ENDS) == 0
    end
end

@testset "a row whose answer cannot be trusted is refused" begin
    (structs, abi, vec, _) = _ou_tables()
    row(id, key, bytes; c_type = key, ret = true) = Dict{String,Any}(
        "id" => id, "key" => key, "bytes" => bytes, "c_type" => c_type, "ret" => ret,
        "expr" => "x", "headers" => String[], "from" => "f$id returns it")
    mktempdir() do dir
        ir = _ou_ir(dir, [(0, 24, 8, 7, 'y', false), (1, 8, 8, 5, 'y', false), (2, 8, 8, 23, 'y', false),
                          (3, 40, 8, 7, 'y', false), (5, 8, 8, 7, 'y', false)];
                    drop = [_OU.helper("copy", 5)])
        p = Dict{String,Any}("skipped" => Dict{String,Any}[],
            "rows" => Dict{String,Any}[row(0, vec, 24), row(1, "Tracked", 8), row(2, "Ref", nothing),
                                       row(3, "Big", 24), row(4, "Absent", 8), row(5, "Half", 8)])
        _OU.checked!(p, ir)
        @test [r["key"] for r in p["rows"]] == [vec, "Tracked"]
        @test p["rows"][1]["size"] == 24 && p["rows"][1]["flags"] == 7
        why = Dict(s["key"] => s["reason"] for s in p["skipped"])
        @test occursin("named a reference", why["Ref"])
        @test occursin("40 bytes where the library's is 24", why["Big"])
        @test occursin("states nothing for it", why["Absent"])
        @test occursin("does not define its functions", why["Half"])

        # A function the library does not export cannot be called.
        runtime = Set{String}(vcat([_OU.helper(k, 0) for k in ("end", "copy", "move")],
                                   [_OU.helper(k, 1) for k in ("end", "copy")]))
        q = deepcopy(p)
        _OU.exported!(q, runtime)
        @test [r["key"] for r in q["rows"]] == [vec]
        @test any(s -> s["key"] == "Tracked" && occursin("does not export", s["reason"]), q["skipped"])
        # "Could not look" refuses nothing.
        @test length(_OU.exported!(deepcopy(p), nothing)["rows"]) == 2

        # The metadata's table: the answers by key, and each function's name.
        m = _OU.metadata(p, structs, abi)
        @test sort!(collect(keys(m["types"]))) == sort!(["Tracked", vec])
        v = m["types"][vec]
        @test (v["size"], v["align"], v["ends"], v["copy"], v["move"], v["bitwise"]) == (24, 8, true, true, true, false)
        @test (v["end_symbol"], v["copy_symbol"], v["move_symbol"]) ==
              ("replibuild_own_end_0", "replibuild_own_copy_0", "replibuild_own_move_0")
        @test m["types"]["Tracked"]["copy"] == false
        @test [s["key"] for s in m["skipped"]] == sort!(["Absent", "Big", "Half", "Ref"])

        # A library built without the unit has no answer for any type.
        r = _OU.refused!(deepcopy(p), "multiple definition of `f`")
        @test isempty(r["rows"])
        @test count(s -> occursin("did not build with its ownership unit: multiple definition", s["reason"]), r["skipped"]) == 2
        @test isempty(_OU.metadata(r, structs, abi)["types"])
    end
end

@testset "an answer is filed under the key the generator will ask with" begin
    (structs, abi, _, fn) = _ou_tables()
    # Planned while the type had no layout here: filed under its spelling.
    row = Dict{String,Any}("id" => 0, "key" => fn, "c_type" => fn, "ret" => false, "bytes" => 32,
                           "size" => 32, "align" => 8, "flags" => 7, "from" => "parameter 1 of f")
    p = Dict{String,Any}("rows" => Dict{String,Any}[row], "skipped" => Dict{String,Any}[])
    @test collect(keys(_OU.metadata(p, structs, abi)["types"])) == [fn]
    # The unit's own debug info gave it one: the final extraction's key is its
    # table entry, and that is where the answer goes.
    structs[fn] = Dict{String,Any}("kind" => "class", "byte_size" => "0x20",
        "members" => [Dict{String,Any}("name" => "a", "c_type" => "long", "offset" => 0, "size" => 8)])
    @test _OU_FG.owned_key(fn, structs, abi) == fn      # the entry's name is the spelling here
    structs2 = Dict{String,Any}("Later" => structs[fn])
    abi2 = Dict{String,Any}("Later" => Dict{String,Any}("byte_size" => "0x20", "pass" => "reference", "empty" => false))
    row2 = merge(row, Dict{String,Any}("key" => "spelled::Later", "c_type" => "spelled::Later"))
    q = Dict{String,Any}("rows" => Dict{String,Any}[row2], "skipped" => Dict{String,Any}[])
    @test collect(keys(_OU.metadata(q, structs2, abi2)["types"])) == ["Later"]
    # A type the final tables no longer know keeps the key it was planned under.
    @test collect(keys(_OU.metadata(q, Dict{String,Any}(), Dict{String,Any}())["types"])) == ["spelled::Later"]
end

# A smart pointer a library returns by value is held, and passed where C++
# takes the object it points at (2026-12-12): its row also asks the compiler
# what `operator->` or `get()` points at, and compiles the function that reads
# the stored pointer (`PTR_PREAMBLE`). The name, or a declaration, only
# nominates.
@testset "a smart pointer's row says what it points at (2026-12-12)" begin
    sp = "shared_ptr<own::Tracked>"
    up = "unique_ptr<own::Tracked, std::default_delete<own::Tracked> >"
    # A demangler for the made-up symbols below.
    names = Dict("_ZN3own6Handle3getEv" => "own::Handle::get()", "_ZNK3own6Handle3getEv" => "own::Handle::get() const",
                 "_ZNK3own5Arrow2ptEv" => "own::Arrow::operator->() const", "_ZN3own4Pick3getEi" => "own::Pick::get(int)",
                 "_ZNK3own4Priv3getEv" => "own::Priv::get() const")
    dm(s) = get(names, s, nothing)
    method(sym; acc = "public") = Dict{String,Any}("symbol" => sym, "accessibility" => acc)
    abi = Dict{String,Any}(
        "Handle" => Dict{String,Any}("methods" => [method("_ZNK3own6Handle3getEv")]),
        "Arrow" => Dict{String,Any}("methods" => [method("_ZNK3own5Arrow2ptEv")]),
        "Pick" => Dict{String,Any}("methods" => [method("_ZN3own4Pick3getEi")]),
        "Priv" => Dict{String,Any}("methods" => [method("_ZNK3own5Priv3getEv"; acc = "private")]))
    @testset "which types are asked" begin
        @test _OU.may_point(sp, abi; demangle = dm) && _OU.may_point(up, abi; demangle = dm)
        @test _OU.may_point("std::shared_ptr<int>", abi; demangle = dm)
        @test _OU.may_point("Handle", abi; demangle = dm) && _OU.may_point("Arrow", abi; demangle = dm)
        # `get(int)` is no accessor of a stored pointer, a private one is no
        # way in, and a name alone that is no smart pointer's is nothing.
        @test !_OU.may_point("Pick", abi; demangle = dm) && !_OU.may_point("Priv", abi; demangle = dm)
        @test !_OU.may_point("weak_ptr<own::Tracked>", abi; demangle = dm)
        @test !_OU.may_point("vector<int, std::allocator<int> >", abi; demangle = dm)
        @test !_OU.may_point("Absent", abi; demangle = dm)
    end

    @testset "the plan marks the row, and only a row nothing else claims" begin
        (structs, record_abi, vec, _) = _ou_tables()
        record_abi[up] = Dict{String,Any}("byte_size" => "0x8", "pass" => "reference", "empty" => false)
        fns = Any[_ou_fn("_ZNK3own5Shape5boxedEi", "own::Shape::boxed(int) const", up; params = Any[_ou_this()]),
                  _ou_fn("_ZNK3own5Shape6pointsEi", "own::Shape::points(int) const", vec; params = Any[_ou_this()])]
        p = _OU.plan(fns, structs, record_abi)
        by_key = Dict(c["key"] => c for c in p["candidates"])
        @test get(by_key[up], "pointer", false) == true
        @test _OU.row_kind(by_key[up]) === :pointer
        @test _OU.row_helpers(by_key[up]) == ("end", "copy", "move", "ptr")
        @test !haskey(by_key[vec], "pointer")              # an array is an array
    end

    @testset "the unit: the preamble only where a row needs it" begin
        row = Dict{String,Any}("id" => 3, "expr" => "std::unique_ptr<own::Tracked>", "from" => "f returns it",
                               "pointer" => true)
        plain = Dict{String,Any}("id" => 4, "expr" => "own::Tracked", "from" => "g returns it")
        text = _OU.unit_text(["own.hpp"], [row, plain])
        lines = split(text, '\n')
        @test any(l -> startswith(l, "RB_OWN_PTR_ROW(3, std::unique_ptr<own::Tracked>)"), lines)
        @test any(l -> startswith(l, "RB_OWN_ROW(4, own::Tracked)"), lines)
        @test sort!(collect(values(_OU.row_of_line(text)))) == [3, 4]
        @test occursin("replibuild_own_ptr_##n", text) && occursin("template <class T> struct own_ptr", text)
        @test !occursin("own_ptr", _OU.unit_text(["own.hpp"], [plain]))
    end

    # IR as clang writes it for a pointer row (the names read off a real
    # compile of `PTR_PREAMBLE`), and one whose type is no smart pointer.
    mktempdir() do dir
        ir = joinpath(dir, "own.ll")
        open(ir, "w") do io
            for (id, flags, pointee) in ((0, 1, "N3own7TrackedE"), (1, 0, "v"))
                println(io, "define weak_odr dso_local void @_ZN16replibuild_force9own_factsILy$(id)ELy8ELy8ELy5EEEvv() #0 comdat {\n  ret void\n}")
                println(io, "define weak_odr dso_local void @_ZN16replibuild_force9ptr_factsILy$(id)ELy$(flags)EEEvv() #0 comdat {\n  ret void\n}")
                println(io, "define weak_odr dso_local void @_ZN16replibuild_force8ptr_typeILy$(id)E$(pointee)EEvv() #0 comdat {\n  ret void\n}")
                for k in ("end", "copy", "move", "ptr")
                    println(io, "define dso_local void @$(_OU.helper(k, id))(ptr noundef %0) #1 {\n  ret void\n}")
                end
            end
        end
        @testset "the compiler's answer, read off the unit's IR" begin
            @test _OU.ptr_facts(ir) == Dict(0 => 1, 1 => 0)
            @test _OU.ptr_types(ir) == Dict(0 => "own::Tracked")          # `void`: points at nothing
            @test isempty(_OU.ptr_facts(joinpath(dir, "absent.ll")))
        end
        @testset "checked, and filed in the metadata" begin
            (structs, record_abi, _, _) = _ou_tables()
            row(id, key) = Dict{String,Any}("id" => id, "key" => key, "c_type" => key, "ret" => true, "bytes" => 8,
                                            "expr" => "x", "headers" => String[], "from" => "f$id returns it",
                                            "pointer" => true)
            p = Dict{String,Any}("skipped" => Dict{String,Any}[], "rows" => Dict{String,Any}[row(0, up), row(1, "Handle")])
            _OU.checked!(p, ir)
            @test [r["key"] for r in p["rows"]] == [up, "Handle"]     # no smart pointer is still a row
            @test p["rows"][1]["ptr"] == Dict{String,Any}("type" => "own::Tracked", "via" => "operator->", "const" => false)
            @test !haskey(p["rows"][2], "ptr")
            m = _OU.metadata(p, structs, record_abi)
            @test m["types"][up]["pointee"] == Dict{String,Any}("type" => "own::Tracked", "symbol" => "replibuild_own_ptr_0",
                                                               "via" => "operator->", "const" => false)
            @test !haskey(m["types"]["Handle"], "pointee")
            # A row whose `ptr` function the unit does not define is refused.
            q = Dict{String,Any}("skipped" => Dict{String,Any}[], "rows" => Dict{String,Any}[row(0, up)])
            _OU.exported!(q, Set{String}([_OU.helper(k, 0) for k in ("end", "copy", "move")]))
            @test isempty(q["rows"])
        end
    end
end

# A std::string a function takes as a parameter on a host whose C++ runtime
# exports no constructor for it (libc++ keeps it out of its ABI): its row also
# compiles `replibuild_own_string_<n>`, a placement new from characters
# (2026-12-01). `OwnershipUnit.string_keys` says which; its own testset is in
# test_std_strings.jl.
@testset "a string row also builds the string from characters (2026-12-01)" begin
    key = "basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char> >"
    spelled = "std::__1::basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char> >"
    (structs, abi, vec, _) = _ou_tables()
    abi[key] = Dict{String,Any}("byte_size" => "0x18", "pass" => "reference", "empty" => false, "scope" => "std::__1")
    takes_ref = _ou_fn("_Z8str_sizeRKNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEE",
                       "str_size(std::__1::basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char> > const&)",
                       "int"; params = Any[Dict{String,Any}("name" => "s", "c_type" => "const $key&")])
    # Taken by `const&` alone: nothing crosses by value, so the type is named by
    # its own name, with the standard headers that name needs.
    p = _OU.plan(Any[takes_ref], structs, abi; strings = [key])
    @test isempty(p["skipped"])
    @test length(p["candidates"]) == 1
    r = p["candidates"][1]
    @test (r["key"], r["expr"], r["string"], r["bytes"]) == (key, spelled, true, 24)
    @test r["headers"] == ["<memory>", "<string>"]
    # Not asked for: no row at all, as before.
    @test isempty(_OU.plan(Any[takes_ref], structs, abi)["candidates"])
    # Asked for a type that also crosses by value: every candidate of it is a
    # string row, and the other types' rows are not.
    takes_val = _ou_fn("_Z10str_size_vNSt3__112basic_stringIcNS_11char_traitsIcEENS_9allocatorIcEEEE",
                       "str_size_v(std::__1::basic_string<char, std::__1::char_traits<char>, std::__1::allocator<char> >)",
                       "int"; params = Any[Dict{String,Any}("name" => "s", "c_type" => key)])
    makes_vec = _ou_fn("_ZN3own4iotaEi", "own::iota(int)", vec; params = Any[Dict{String,Any}("name" => "n", "c_type" => "int")])
    q = _OU.plan(Any[takes_val, makes_vec], structs, abi; strings = [key])
    @test all(c -> get(c, "string", false) == (c["key"] == key), q["candidates"])
    @test count(c -> c["key"] == key, q["candidates"]) >= 1
    # Without the scope its definition was read in, nothing can name it: said why.
    delete!(abi[key], "scope")
    s = _OU.plan(Any[takes_ref], structs, abi; strings = [key])
    @test isempty(s["candidates"]) && length(s["skipped"]) == 1 && s["skipped"][1]["key"] == key
    @test occursin("scope its definition was read in is not known", s["skipped"][1]["reason"])

    # The unit: the string preamble once, before the rows, only in a unit with
    # a string row; each row one line, traced back to its id.
    rows = Any[Dict{String,Any}("id" => 0, "expr" => "decltype(replibuild_force::own_args<int>::m(&::make_self))",
                               "from" => "_Z9make_selfi returns it"),
               Dict{String,Any}("id" => 2, "expr" => spelled, "from" => "its own name", "string" => true)]
    text = _OU.unit_text(["<memory>", "<string>"], rows)
    lines = split(text, '\n')
    @test count(l -> occursin("struct own_string", l), lines) == 1
    @test findfirst(l -> occursin("struct own_string", l), lines) < findfirst(l -> startswith(l, "RB_OWN_"), lines)
    @test "RB_OWN_STRING_ROW(2, $spelled)   // its own name" in lines
    @test sort!(collect(values(_OU.row_of_line(text)))) == [0, 2]
    @test occursin("replibuild_own_string_##n(void* d, const char* p, std::size_t len)", text)
    # The constructor call is guarded by the allocator's own question: a type
    # whose allocator cannot be made by default has no constructor from a
    # pointer and a length, still compiles, and its row keeps its other three
    # functions (`is_constructible` of it is a hard error in libc++'s default
    # argument, measured with clang 23).
    @test occursin("typedef std::is_default_constructible<typename V::allocator_type> can;", text)
    @test occursin("static int from(void* d, const char* p, std::size_t n) { return from_(can(), d, p, n); }", text)
    @test occursin("static int from_(std::false_type, void*, const char*, std::size_t) { return 2; }", text)
    @test _OU.helper("string", 2) == "replibuild_own_string_2"
    @test _OU.row_helpers(rows[2]) == ("end", "copy", "move", "string")
    @test _OU.row_helpers(rows[1]) == ("end", "copy", "move")
    # A unit with no string row is the text it always was: the string preamble
    # is apart from the shared one, so no library's debug lines move.
    plain = _OU.unit_text(["<memory>"], rows[1:1])
    @test !occursin("own_string", plain) && !occursin("RB_OWN_STRING_ROW", plain) && !occursin("<cstddef>", plain)
    @test !occursin("own_string", _OU.PREAMBLE)

    # The compiled unit: a string row must define and export its builder too,
    # and the metadata names it beside the other three.
    mktempdir() do dir
        ir = _ou_ir(dir, [(2, 24, 8, 7, 'y', false), (3, 24, 8, 7, 'y', false)])
        open(ir, "a") do io
            println(io, "define dso_local i32 @$(_OU.helper("string", 2))(ptr noundef %0, ptr noundef %1, i64 noundef %2) #1 {")
            println(io, "  ret i32 0\n}")
        end
        row(id) = Dict{String,Any}("id" => id, "key" => id == 2 ? key : "$key#$id", "bytes" => 24, "c_type" => key,
                                   "ret" => false, "expr" => spelled, "headers" => String[], "from" => "its own name",
                                   "string" => true)
        p = Dict{String,Any}("rows" => Dict{String,Any}[row(2), row(3)], "skipped" => Dict{String,Any}[])
        _OU.checked!(p, ir)
        @test [r["id"] for r in p["rows"]] == [2]
        @test any(s -> s["key"] == "$key#3" && occursin("does not define its functions", s["reason"]), p["skipped"])
        # Exported, or nothing could call it.
        all4 = Set{String}([_OU.helper(k, 2) for k in ("end", "copy", "move", "string")])
        @test length(_OU.exported!(deepcopy(p), all4)["rows"]) == 1
        q = _OU.exported!(deepcopy(p), setdiff(all4, [_OU.helper("string", 2)]))
        @test isempty(q["rows"]) && occursin("does not export", q["skipped"][end]["reason"])
        m = _OU.metadata(p, structs, abi)
        @test m["types"][key]["string_symbol"] == "replibuild_own_string_2"
        @test m["types"][key]["end_symbol"] == "replibuild_own_end_2"
        # A row that is not a string row names no builder.
        p2 = deepcopy(p)
        delete!(p2["rows"][1], "string")
        @test !haskey(_OU.metadata(p2, structs, abi)["types"][key], "string_symbol")
    end
end

@testset "the build keeps the unit's functions out of the library's API" begin
    src = compiler_source()
    # Its three functions per row are never wrapped as functions...
    @test occursin("startswith(mangled_name, \"replibuild_own_\") && continue", src)
    # ...count as ours where a DLL's export intent is read...
    @test occursin("occursin(\"replibuild_own_\", line)", src)
    # ...and a stale unit never shapes a build's first link.
    @test occursin("rm(_own_unit_path(config); force=true)", src)
    @test _OU.HELPER_PREFIX == "replibuild_own_"
end
