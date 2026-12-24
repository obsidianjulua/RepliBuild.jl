# test/test_text_views.jl — text every way but `const char*` (2026-12-05).
# Toolchain-free: metadata and IR shaped like what clang 23 writes.
#
# Three rules, each with its own derivation:
#
#   * A parameter that MAY be a view of characters (`std::string_view`, a
#     library's own) is nominated by `FunctionGen.text_view_key`; the build
#     puts it to its compiler (`OwnershipUnit`: a `view` row, `VIEW_PREAMBLE`,
#     `view_facts`), and only a type the compiler says is one is in the
#     metadata's `ownership.views`. GeneratorCpp then takes a Julia string
#     there (`_view_param_plan`) and the body builds the view for the length
#     of the call (`StdStrings.view_arg`).
#   * A `std::string` with an allocator of its own has no constructor a
#     wrapper may call by its symbol; the build compiles a function that
#     builds one (`string_keys`), and the row's own function ends it.
#   * A `const std::string&` return is read into a `String` where the library
#     keeps it (`_string_ref_return_plan`), with the address under `<name>_ptr`.
#
#   * A view a function RETURNS, or a record HOLDS, comes back as a `String`
#     (2026-12-23), read by one more function of the view's row
#     (`replibuild_own_viewread_<n>`, convention 2); a library built before has
#     none, and its functions return the struct with a comment saying so.
#
# The live calls are devtests' test_text_views_live.jl and
# test_text_views_back_live.jl.

using Test
using RepliBuild

const _TV_FG = RepliBuild.JLCSIRGenerator.FunctionGen
const _TV_OU = RepliBuild.OwnershipUnit
const _TV_SS = RepliBuild.StdStrings
const _TV_W = RepliBuild.Wrapper

const _TV_SV = "basic_string_view<char, std::char_traits<char> >"
const _TV_STR = "basic_string<char, std::char_traits<char>, std::allocator<char> >"
const _TV_OWN = "basic_string<char, std::char_traits<char>, txt::Counting<char> >"

_tv_row(sym; access = "public", deleted = false) =
    Dict{String,Any}("symbol" => sym, "accessibility" => access, "deleted" => deleted, "artificial" => false)
# What the build records for a library's own view class (read off the fixture's metadata).
_tv_view_abi(; ctor = "_ZN3txt4ViewC4EPKcm", data = "_ZNK3txt4View4dataEv", size = "_ZNK3txt4View4sizeEv", kw...) =
    Dict{String,Any}("byte_size" => "0x10", "pass" => "value", "scope" => "txt",
                     "constructors" => Any[_tv_row(ctor; kw...), _tv_row("_ZN3txt4ViewC4Ev")],
                     "methods" => Any[_tv_row(data), _tv_row(size)])
_tv_member(name, ct, jt, off) = Dict{String,Any}("name" => name, "c_type" => ct, "julia_type" => jt, "offset" => off, "size" => 8)
const _TV_STRUCTS = Dict{String,Any}(
    "View" => Dict{String,Any}("kind" => "class", "byte_size" => "0x10", "scope" => "txt", "scopes" => Any["txt"],
                               "members" => Any[_tv_member("data_", "const char*", "Ptr{UInt8}", "0x0"),
                                                _tv_member("size_", "size_t", "Csize_t", "0x8")]),
    _TV_SV => Dict{String,Any}("kind" => "class", "byte_size" => "0x10", "scope" => "std", "scopes" => Any["std"],
                               "toolchain" => true,
                               "members" => Any[_tv_member("_M_len", "size_t", "Csize_t", "0x0"),
                                                _tv_member("_M_str", "const char*", "Ptr{UInt8}", "0x8")]))
const _TV_ABI = Dict{String,Any}(
    "View" => _tv_view_abi(),
    _TV_SV => Dict{String,Any}("byte_size" => "0x10", "pass" => "value", "scope" => "std"))

@testset "which parameters may be a view of characters" begin
    key(c; structs = _TV_STRUCTS, abi = _TV_ABI) = _TV_FG.text_view_key(c, structs, abi)
    @testset "the positions: by value and by const reference" begin
        @test key(_TV_SV) == _TV_SV
        @test key("const $_TV_SV&") == _TV_SV
        @test key("$_TV_SV const&") == _TV_SV
        @test key("const $_TV_SV") == _TV_SV
        @test key("View") == "View"
        @test key("const View&") == "View"
        # Not: one the callee may write, one it may steal from, an address.
        @test key("$_TV_SV&") === nothing
        @test key("$_TV_SV&&") === nothing
        @test key("const $_TV_SV*") === nothing
        @test key("View*") === nothing
        @test key("View[2]") === nothing
    end
    @testset "the standard view, by its name" begin
        # Spelled with its scope, as a demangled name spells it.
        @test key("std::$_TV_SV") == _TV_SV
        @test key("const std::$_TV_SV&") == _TV_SV
        # Taken by reference alone, the build has no record of it: its bare spelling.
        @test key("const $_TV_SV&"; structs = Dict{String,Any}(), abi = Dict{String,Any}()) == _TV_SV
        @test key("const std::$_TV_SV&"; structs = Dict{String,Any}(), abi = Dict{String,Any}()) == _TV_SV
        # Only of `char`.
        for wide in ("wchar_t", "char16_t", "char32_t", "char8_t")
            w = "basic_string_view<$wide, std::char_traits<$wide> >"
            @test key(w) === nothing
            @test key("const $w&") === nothing
        end
        # A string owns its characters and has rules of its own.
        @test key(_TV_STR; abi = Dict{String,Any}(_TV_STR => _tv_view_abi())) === nothing
        @test key("const $_TV_OWN&") === nothing
    end
    @testset "a library's own, by what it declares" begin
        abi(e) = Dict{String,Any}("View" => e)
        @test key("View"; abi = abi(_tv_view_abi())) == "View"
        # `size_t` is `unsigned long long` on LLP64, and a member may carry an ABI tag.
        @test key("View"; abi = abi(_tv_view_abi(ctor = "_ZN3txt4ViewC4EPKcy"))) == "View"
        @test key("View"; abi = abi(_tv_view_abi(ctor = "_ZN3txt4ViewC2B5v1234EPKcm",
                                                 data = "_ZNK3txt4View4dataB5v1234Ev"))) == "View"
        # No constructor from characters and a count; a private one; a deleted one.
        @test key("View"; abi = abi(_tv_view_abi(ctor = "_ZN3txt4ViewC4EPKc"))) === nothing
        @test key("View"; abi = abi(_tv_view_abi(ctor = "_ZN3txt4ViewC4EPKwm"))) === nothing
        @test key("View"; abi = abi(_tv_view_abi(access = "private"))) === nothing
        @test key("View"; abi = abi(_tv_view_abi(deleted = true))) === nothing
        # No `data()`, or no `size()`.
        @test key("View"; abi = abi(_tv_view_abi(data = "_ZNK3txt4View5beginEv"))) === nothing
        @test key("View"; abi = abi(_tv_view_abi(size = "_ZNK3txt4View6lengthEv"))) === nothing
        # A plain record of a pointer and a number declares nothing.
        @test key("Entry"; abi = Dict{String,Any}("Entry" => Dict{String,Any}("byte_size" => "0x10", "pass" => "value"))) === nothing
        @test key("int") === nothing && key("void") === nothing && key("") === nothing
    end
end

# A function row as the build writes one.
_tv_fn(mangled, demangled, ret, params; name = "f", source = "dwarf") =
    Dict{String,Any}("name" => name, "mangled" => mangled, "demangled" => demangled, "class" => "txt",
                     "is_method" => false, "is_vararg" => false, "is_noexcept" => false, "has_object_pointer" => false,
                     "parameters_source" => source, "return_type_source" => "dwarf",
                     "parameters" => Any[Dict{String,Any}("name" => "a$i", "c_type" => c, "julia_type" => j, "position" => i - 1)
                                         for (i, (c, j)) in enumerate(params)],
                     "return_type" => Dict{String,Any}("c_type" => ret, "julia_type" => ret == "int" ? "Cint" : "Csize_t"))

const _TV_FNS = Any[
    _tv_fn("_ZN3txt11view_lengthESt17basic_string_viewIcSt11char_traitsIcEE",
           "txt::view_length(std::basic_string_view<char, std::char_traits<char> >)", "size_t",
           [(_TV_SV, _TV_SV)]; name = "view_length"),
    _tv_fn("_ZN3txt10view_countERKSt17basic_string_viewIcSt11char_traitsIcEEc",
           "txt::view_count(std::basic_string_view<char, std::char_traits<char> > const&, char)", "int",
           [("const $_TV_SV&", "Ref{$_TV_SV}"), ("char", "UInt8")]; name = "view_count"),
    _tv_fn("_ZN3txt14own_view_firstERKNS_4ViewE", "txt::own_view_first(txt::View const&)", "int",
           [("const View&", "Ref{View}")]; name = "own_view_first"),
    _tv_fn("_ZN3txt15own_view_lengthENS_4ViewE", "txt::own_view_length(txt::View)", "size_t",
           [("View", "View")]; name = "own_view_length")]

@testset "the plan: one row per type that may be a view" begin
    plan = _TV_OU.plan(_TV_FNS, _TV_STRUCTS, _TV_ABI)
    cands = plan["candidates"]
    @test sort!(unique(String[c["key"] for c in cands])) == ["View", _TV_SV]
    @test all(c -> get(c, "view", false) == true && get(c, "view_only", false) == true, cands)
    @test all(c -> _TV_OU.row_kind(c) === :view, cands)
    @test all(c -> _TV_OU.row_helpers(c) == ("end", "copy", "move", "view", "viewread"), cands)
    # Written as the type, never as a reference to it: by a parameter's
    # spelling with its `const&` cut, and by its own name.
    exprs = Dict(k => String[c["expr"] for c in cands if c["key"] == k] for k in ("View", _TV_SV))
    @test exprs["View"] == ["txt::View"]
    @test exprs[_TV_SV] == ["std::$_TV_SV"]
    @test !any(c -> occursin('&', c["expr"]) || occursin("const", c["expr"]), cands)
    # DWARF's size goes along, to be checked against the compiler's.
    @test all(c -> c["bytes"] == 16, cands)
    # The standard header for a standard name.
    @test "<string_view>" in only(c for c in cands if c["key"] == _TV_SV)["headers"]
    @test isempty(plan["skipped"])

    @test _TV_OU._value_spelling("std::string_view const&") == "std::string_view"
    @test _TV_OU._value_spelling("const txt::View&") == "txt::View"
    @test _TV_OU._value_spelling("txt::View") == "txt::View"
    @test _TV_OU._value_spelling("txt::View&&") == "txt::View&&"       # never a view position, left alone

    # The standard view taken by reference alone, in a library no function of
    # which crosses one by value: no record, no scope. It is in `std`.
    # It is in `std`, by the parameter's spelling and by its own name: one line.
    alone = _TV_OU.plan(Any[_tv_fn("_Z1fRKSt17basic_string_viewIcSt11char_traitsIcEE",
                                   "f(std::basic_string_view<char, std::char_traits<char> > const&)", "int",
                                   [("const $_TV_SV&", "Ref{Any}")])], Dict{String,Any}(), Dict{String,Any}())
    @test [(c["key"], c["expr"], c["bytes"]) for c in alone["candidates"]] == [(_TV_SV, "std::$_TV_SV", nothing)]
    # ...and by its own name alone where the function's name cannot be read.
    unread = _TV_OU.plan(Any[_tv_fn("_Z1fRKSt17basic_string_viewIcSt11char_traitsIcEE", "f(...)", "int",
                                    [("const $_TV_SV&", "Ref{Any}")])], Dict{String,Any}(), Dict{String,Any}())
    @test [(c["key"], c["expr"], c["from"]) for c in unread["candidates"]] == [(_TV_SV, "std::$_TV_SV", "its own name")]

    # A library with no such parameter plans nothing, as before.
    none = _TV_OU.plan(Any[_tv_fn("_Z1gi", "g(int)", "int", [("int", "Cint")])], _TV_STRUCTS, _TV_ABI)
    @test isempty(none["candidates"]) && isempty(none["skipped"])
end

@testset "the unit: a view row and its block, only where there is one" begin
    rows = _TV_OU.plan(_TV_FNS, _TV_STRUCTS, _TV_ABI)["candidates"]
    text = _TV_OU.unit_text(["text.hpp"], rows)
    @test occursin("RB_OWN_VIEW_ROW($(rows[1]["id"]), txt::View)", text)
    @test occursin("#define RB_OWN_VIEW_ROW(n, ...)", text)
    @test occursin("replibuild_own_view_##n", text) && occursin("replibuild_own_viewread_##n", text)
    # The convention the unit states is the one the metadata carries and the runtime serves.
    @test occursin("view_facts<n, $(_TV_OU.VIEW_VERSION), ", _TV_OU.VIEW_PREAMBLE)
    @test _TV_OU.VIEW_VERSION == _TV_SS.VIEW_CONVENTION && _TV_SS.VIEW_CONVENTION in _TV_SS.VIEW_SERVED && 1 in _TV_SS.VIEW_SERVED
    # Every row is one line, read back by its id.
    ids = _TV_OU.row_of_line(text)
    @test sort!(collect(values(ids))) == sort!(Int[r["id"] for r in rows])
    for (line, id) in ids
        @test startswith(split(text, '\n')[line], "RB_OWN_VIEW_ROW($id, ")
    end
    # What the compiler is asked: built from a pointer and a count, read back
    # as exactly a `const char*` and a count, and its bytes are the object.
    for asked in ("std::is_constructible<T, const char*, std::size_t>", "std::is_trivially_copyable<T>",
                  "std::is_trivially_destructible<T>", "view_val<const T&>().data()), const char*>",
                  "view_val<const T&>().size()")
        @test occursin(asked, _TV_OU.VIEW_PREAMBLE)
    end
    # The block includes one header, and no string's.
    @test [m.captures[1] for m in eachmatch(r"#include <([^>]+)>", _TV_OU.VIEW_PREAMBLE)] == ["cstddef"]
    # A unit with no view row is the text it was: the block is not in it.
    plain = Dict{String,Any}("id" => 0, "key" => "Box", "expr" => "Box", "from" => "its own name", "headers" => String[])
    without = _TV_OU.unit_text(["text.hpp"], Any[plain])
    @test !occursin("view_shape", without) && !occursin("RB_OWN_VIEW_ROW", without)
    @test occursin("RB_OWN_ROW(0, Box)", without)
    # A string row and a function row are still written as they were.
    @test _TV_OU.row_kind(merge(plain, Dict("string" => true, "view" => true))) === :string
    @test _TV_OU.row_kind(merge(plain, Dict("function" => true, "view" => true))) === :function
    @test _TV_OU.row_kind(plain) === :plain
    @test _TV_OU.helper("view", 7) == "replibuild_own_view_7"
end

# IR as clang writes it for a row: the instantiations whose names state the
# facts, and the row's functions.
function _tv_ir(dir, rows)
    path = joinpath(dir, "own.ll")
    open(path, "w") do io
        println(io, "target triple = \"x86_64-pc-linux-gnu\"")
        for (id, size, flags, view) in rows
            println(io, "define weak_odr dso_local void @_ZN16replibuild_force9own_factsILy$(id)ELy$(size)ELy8ELy$(flags)EEEvv() #0 comdat {\n  ret void\n}")
            view === nothing ||
                println(io, "define weak_odr dso_local void @_ZN16replibuild_force10view_factsILy$(id)ELy2ELy$(view)EEEvv() #0 comdat {\n  ret void\n}")
            for k in ("end", "copy", "move", "view", "viewread")
                println(io, "define dso_local i32 @$(_TV_OU.helper(k, id))(ptr noundef %0) #1 {\n  ret i32 0\n}")
            end
        end
    end
    return path
end

@testset "the compiler's answer decides" begin
    mktempdir() do dir
        # Row 0 is a view; row 1 was nominated and is none (it owns its
        # characters: not trivially copyable); row 2 states no view facts at all.
        row(id, key; kw...) = merge(Dict{String,Any}("id" => id, "key" => key, "expr" => key, "from" => "parameter 1 of f$id",
                                                     "headers" => String[], "c_type" => key, "ret" => false, "bytes" => 16,
                                                     "view" => true, "view_only" => true), Dict{String,Any}(String(k) => v for (k, v) in kw))
        ir = _tv_ir(dir, [(0, 16, 14, 1), (1, 16, 7, 0), (2, 16, 14, nothing), (3, 24, 7, 0)])
        @test _TV_OU.view_facts(ir) == Dict(i => (version = 2, flags = f) for (i, f) in (0 => 1, 1 => 0, 3 => 0))
        @test isempty(_TV_OU.view_facts(joinpath(dir, "absent.ll")))
        plan = Dict{String,Any}("rows" => Any[row(0, "View"), row(1, "Owner"), row(2, "Odd"),
                                              # Crossed by value too: the row keeps its three functions.
                                              row(3, "Kept"; bytes = 24, view_only = false)],
                                "skipped" => Any[])
        _TV_OU.checked!(plan, ir)
        @test [r["key"] for r in plan["rows"]] == ["View", "Kept"]
        @test plan["rows"][1]["view_is"] == true
        @test !haskey(plan["rows"][2], "view_is")
        why = Dict(s["key"] => s["reason"] for s in plan["skipped"])
        @test occursin("named no view of characters", why["Owner"])
        @test occursin("named no view of characters", why["Odd"])
        # A size other than the library's is another type: refused, as any row.
        wrong = Dict{String,Any}("rows" => Any[row(0, "View"; bytes = 24)], "skipped" => Any[])
        _TV_OU.checked!(wrong, ir)
        @test isempty(wrong["rows"]) && occursin("16 bytes where the library's is 24", wrong["skipped"][1]["reason"])

        md = _TV_OU.metadata(plan, Dict{String,Any}(), Dict{String,Any}())
        # A view has an entry of its own, with the function that builds one...
        @test md["views"] == Dict{String,Any}("View" => Dict{String,Any}(
            "version" => 2, "size" => 16, "align" => 8, "symbol" => "replibuild_own_view_0",
            "read_symbol" => "replibuild_own_viewread_0", "from" => "parameter 1 of f0"))
        # ...and none among the types held and ended: it is its bytes.
        @test !haskey(md["types"], "View")
        @test haskey(md["types"], "Kept") && !haskey(md["views"], "Kept")
        @test sort!(String[s["key"] for s in md["skipped"]]) == ["Odd", "Owner"]
        # With no view, the metadata has no such table: it is what it was.
        @test !haskey(_TV_OU.metadata(Dict{String,Any}("rows" => Any[], "skipped" => Any[]),
                                      Dict{String,Any}(), Dict{String,Any}()), "views")
        # The builder and the reader have to be in the library, like a row's other functions.
        exported = Dict{String,Any}("rows" => Any[merge(row(0, "View"), Dict{String,Any}("flags" => 14, "size" => 16, "align" => 8))],
                                    "skipped" => Any[])
        _TV_OU.exported!(exported, Set(["replibuild_own_end_0", "replibuild_own_copy_0", "replibuild_own_move_0"]))
        @test isempty(exported["rows"]) && occursin("does not export", exported["skipped"][1]["reason"])
    end
end

@testset "a string with its own allocator gets a function that builds one" begin
    layout(; kw...) = merge(Dict{String,Any}("char_type" => "char", "destructor" => "_ZN…D4Ev", "leaves" => Any[]),
                            Dict{String,Any}(String(k) => v for (k, v) in kw))
    abi(lay) = Dict{String,Any}(_TV_OWN => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20", "string_layout" => lay))
    fn(c) = _tv_fn("_Z1f", "f()", "int", [(c, "Any")])
    # No constructor recorded for it: its constructor takes its allocator.
    own = abi(layout(constructor = nothing, constructor_allocator = nothing))
    @test _TV_OU.string_keys(Any[fn("const $_TV_OWN&")], own) == [_TV_OWN]
    @test _TV_OU.string_keys(Any[fn(_TV_OWN)], own) == [_TV_OWN]
    @test isempty(_TV_OU.string_keys(Any[fn("$_TV_OWN&"), fn("$_TV_OWN*")], own))
    # Metadata from before constructors were recorded says nothing either way.
    @test isempty(_TV_OU.string_keys(Any[fn("const $_TV_OWN&")], abi(layout())))
    # A recorded constructor an image exports is called by its symbol, as before.
    @test isempty(_TV_OU.string_keys(Any[fn("const $_TV_OWN&")], abi(layout(constructor = "_ZN…C4EPKcmRKS3_", constructor_bound = true))))
    @test isempty(_TV_OU.string_keys(Any[fn("const $_TV_OWN&")], abi(layout(constructor = nothing, char_type = "wchar_t"))))

    @testset "the wrapper builds through it, and ends through the row" begin
        types = Dict{String,Any}(_TV_OWN => Dict{String,Any}("end_symbol" => "replibuild_own_end_5",
                                                             "string_symbol" => "replibuild_own_string_5"))
        @test _TV_W._string_param_plan("const $_TV_OWN&", own; own_types = types) ==
              (_TV_OWN, 32, "replibuild_own_string_5", nothing, "replibuild_own_end_5")
        @test _TV_W._string_param_plan(_TV_OWN, own; own_types = types)[3] == "replibuild_own_string_5"
        # No function compiled: the stand-in, with the build's reason when it has one.
        @test _TV_W._string_param_plan("const $_TV_OWN&", own) ==
              "std::string `$_TV_OWN` takes its byte stand-in: the DWARF declares no constructor from a " *
              "`const char*` and a length for it"
        why = _TV_W._string_param_plan("const $_TV_OWN&", own; own_skipped = Dict(_TV_OWN => "does not compile: x"))
        @test endswith(why, "and the build could not compile a function that builds one: does not compile: x")
        # A builder without the function that ends is no plan.
        @test _TV_W._string_param_plan("const $_TV_OWN&", own;
                                       own_types = Dict{String,Any}(_TV_OWN => Dict{String,Any}("string_symbol" => "s"))) isa String
    end

    @testset "returned by value, it is ended by the row's function" begin
        leaf(path, ct, off) = Dict{String,Any}("path" => path, "c_type" => ct, "offset" => off, "size" => 8)
        leaves = Any[leaf("_M_dataplus._M_p", "char*", 0), leaf("_M_string_length", "size_t", 8)]
        dtor = "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcEN3txt8CountingIcEEED4Ev"
        ra = abi(layout(constructor = nothing, leaves = leaves, destructor = dtor))
        types = Dict{String,Any}(_TV_OWN => Dict{String,Any}("end_symbol" => "replibuild_own_end_5"))
        plan = _TV_W._string_return_plan(_TV_OWN, ra; own_types = types)
        @test plan isa Tuple && plan[2] == "replibuild_own_end_5"
        # With no such function, the destructor the DWARF declares, as before.
        @test _TV_W._string_return_plan(_TV_OWN, ra)[2] == replace(dtor, "D4Ev" => "D1Ev")
        # The standard string keeps the C++ runtime's destructor, whatever the build compiled.
        sra = Dict{String,Any}(_TV_STR => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20",
                  "string_layout" => layout(constructor = "_ZN…C4EPKcmRKS3_", leaves = leaves, destructor = "_ZN3stdD4Ev")))
        @test _TV_W._string_return_plan(_TV_STR, sra; own_types = Dict{String,Any}(
                  _TV_STR => Dict{String,Any}("end_symbol" => "replibuild_own_end_3")))[2] == "_ZN3stdD1Ev"
    end
end

@testset "the wrapper's plan for a view parameter" begin
    views = Dict{String,Any}(
        "View" => Dict{String,Any}("size" => 16, "align" => 8, "symbol" => "replibuild_own_view_2"),
        _TV_SV => Dict{String,Any}("size" => 16, "align" => 8, "symbol" => "replibuild_own_view_7"))
    bound(t) = t in ("View", "basic_string_view_char_std_char_traits_char")
    plan(c, ct; own_views = views, structs = _TV_STRUCTS, b = bound) =
        _TV_W._view_param_plan(c, ct, structs, _TV_ABI; own_views, bound = b)
    # By reference: the address of the view, whatever the position is typed as.
    @test plan("const View&", "Ref{View}") == (key = "View", size = 16, symbol = "replibuild_own_view_2", byref = true)
    @test plan("const $_TV_SV&", "Ptr{Cvoid}") == (key = _TV_SV, size = 16, symbol = "replibuild_own_view_7", byref = true)
    # By value: a value of the position's own struct.
    @test plan("View", "View") == (key = "View", size = 16, symbol = "replibuild_own_view_2", byref = false)
    @test plan(_TV_SV, "basic_string_view_char_std_char_traits_char").byref == false
    # ...so not where the module has no struct of the type, or one of another size.
    @test plan("View", "Any") === nothing
    @test plan("View", "View"; b = _ -> false) === nothing
    @test plan("View", "View"; structs = Dict{String,Any}()) === nothing
    @test plan("View", "View"; structs = Dict{String,Any}("View" => merge(_TV_STRUCTS["View"], Dict("byte_size" => "0x18")))) === nothing
    # The name only nominates: with no answer from the compiler, nothing.
    @test plan("View", "View"; own_views = Dict{String,Any}()) === nothing
    @test plan("const View&", "Ref{View}"; own_views = Dict{String,Any}(_TV_SV => views[_TV_SV])) === nothing
    @test plan("const View&", "Ref{View}"; own_views = Dict{String,Any}("View" => Dict{String,Any}("size" => 16))) === nothing
    # Not a view position.
    @test plan("View&", "Ref{View}") === nothing
    @test plan("View*", "Ptr{View}") === nothing
    @test plan("int", "Cint") === nothing

    @test _TV_W._view_param_spelling("View") == "Union{AbstractString, View}"
    @test _TV_W._view_param_spelling("Ref{View}") == "Union{AbstractString, Ref{View}}"
    @test _TV_W._view_param_spelling("Union{Ptr{View}, Ref{View}}") == "Union{AbstractString, Union{Ptr{View}, Ref{View}}}"
    @test _TV_W._view_param_spelling("Any") == "Any"
    @test Meta.parse(_TV_W._view_param_spelling("Union{Ptr{View}, Ref{View}}")) isa Expr
end

@testset "a const std::string& return" begin
    leaf(path, ct, off) = Dict{String,Any}("path" => path, "c_type" => ct, "offset" => off, "size" => 8)
    lay(ct = "char") = Dict{String,Any}("char_type" => ct, "destructor" => "_ZN…D4Ev",
                                        "leaves" => Any[leaf("_M_dataplus._M_p", "char*", 0), leaf("_M_string_length", "size_t", 8)])
    wkey = "basic_string<wchar_t, std::char_traits<wchar_t>, std::allocator<wchar_t> >"
    ra = Dict{String,Any}(_TV_STR => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20", "string_layout" => lay()),
                          _TV_OWN => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20", "string_layout" => lay()),
                          wkey => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20", "string_layout" => lay("wchar_t")))
    plan(c; abi = ra) = _TV_W._string_ref_return_plan(c, abi)
    @test plan("const $_TV_STR&") isa _TV_SS.Reader
    @test plan("$_TV_STR const&") isa _TV_SS.Reader
    @test plan("const std::__cxx11::$_TV_STR&") isa _TV_SS.Reader
    # Its allocator does not matter: only the characters and their count are read.
    @test plan("const $_TV_OWN&") isa _TV_SS.Reader
    @test plan("const $_TV_STR&") == _TV_SS.Reader(:pointer_length, 0, 8)
    # The address, as before: a reference the caller may write through, an
    # rvalue reference, a pointer, a value, a wide string.
    @test plan("$_TV_STR&") === nothing
    @test plan("const $_TV_STR&&") === nothing
    @test plan("const $_TV_STR*") === nothing
    @test plan("const $_TV_STR*&") === nothing
    @test plan(_TV_STR) === nothing
    @test plan("const $wkey&") === nothing
    @test plan("const int&") === nothing && plan("void") === nothing
    # Metadata from before the layout was recorded, and a layout nothing decodes.
    @test plan("const $_TV_STR&"; abi = Dict{String,Any}(_TV_STR => Dict{String,Any}("pass" => "reference"))) === nothing
    @test plan("const $_TV_STR&"; abi = Dict{String,Any}()) === nothing
    @test plan("const $_TV_STR&"; abi = Dict{String,Any}(_TV_STR => Dict{String,Any}(
               "string_layout" => Dict{String,Any}("char_type" => "char", "leaves" => Any[leaf("odd", "char*", 0)])))) === nothing

    @testset "the two functions" begin
        r = plan("const $_TV_STR&")
        text = _TV_W._string_ref_wrapper_pair("txt_name", "obj::Any", "    # how the call is made\n    ",
                                              "invoke(\"thunk\", Ptr{Cvoid}, obj)", r; doc_comment = "\"\"\"\ndoc\n\"\"\"")
        ex = Meta.parseall(text)
        @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)
        @test occursin("function txt_name(obj::Any)::String\n", text)
        @test occursin("ptr = Base.convert(Ptr{Cvoid}, invoke(\"thunk\", Ptr{Cvoid}, obj))", text)
        @test occursin("return RepliBuild.StdStrings.read_string(ptr, RepliBuild.StdStrings.Reader(:pointer_length, 0, 8, -1, -1, -1, 0))", text)
        @test occursin("function txt_name_ptr(obj::Any)\n", text)
        @test occursin("    return invoke(\"thunk\", Ptr{Cvoid}, obj)\nend", text)
        # Two methods, of two names.
        @test length(collect(eachmatch(r"\nfunction txt_name(?:_ptr)?\(", "\n" * text))) == 2
        # Where the library has a function of the sibling's name, the
        # sibling is not written: one method defined twice does not load.
        alone = _TV_W._string_ref_wrapper_pair("txt_name", "obj::Any", "    ", "invoke(\"thunk\", Ptr{Cvoid}, obj)", r; with_ptr = false)
        @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(alone).args)
        @test occursin("function txt_name(obj::Any)::String\n", alone) && !occursin("function txt_name_ptr(", alone)
        @test occursin("# The address of this std::string is not offered as `txt_name_ptr`", alone)
    end
end

@testset "the runtime: what is no string passes as it came" begin
    lib = Base.Libc.Libdl.dlpath(Base.Libc.Libdl.dlopen(Base.libllvm_path()))
    for x in (Ptr{Cvoid}(UInt(0x1234)), Ref(1), (0x01, 0x02), 7)
        @test _TV_SS.view_arg(x, 16, lib, "no_such_symbol", "f") === x
        @test _TV_SS.view_pointer(x) === x
        @test _TV_SS.view_value(NTuple{2,UInt}, x) === x
    end
    # A view the library built is its bytes: by reference their address, by
    # value the wrapper's struct read from them.
    s = "held"
    v = _TV_SS.TextView(collect(reinterpret(UInt8, UInt[4, 7])), s)
    @test _TV_SS.view_pointer(v) == Ptr{Cvoid}(pointer(v.slot))
    @test _TV_SS.view_value(NTuple{2,UInt}, v) == (UInt(4), UInt(7))
    @test v.keep === s
    # A wrapper's struct of another size is a wrapper of another build.
    @test_throws ErrorException _TV_SS.view_value(NTuple{3,UInt}, v)
    @test_throws ErrorException _TV_SS.view_value(String, v)
    # A library without the builder: an error that says so, before any call.
    err = try _TV_SS.view_arg("abc", 16, lib, "replibuild_own_view_99", "txt_f"); nothing catch e; e end
    @test err isa ErrorException
    @test occursin("txt_f: ", sprint(showerror, err)) && occursin("replibuild_own_view_99", sprint(showerror, err))
    @test occursin("not from the same build", sprint(showerror, err))
end

@testset "the wrapper: the signature, the body, the sibling" begin
    leaf(path, ct, off) = Dict{String,Any}("path" => path, "c_type" => ct, "offset" => off, "size" => 8)
    strlay = Dict{String,Any}("char_type" => "char", "destructor" => "_ZN…D4Ev",
                              "leaves" => Any[leaf("_M_dataplus._M_p", "char*", 0), leaf("_M_string_length", "size_t", 8)])
    fns = Any[deepcopy(f) for f in _TV_FNS]
    # A C string beside a view under one name, a view beside a scalar, and a
    # function C++ declares noexcept.
    push!(fns, _tv_fn("_ZN3txt7kind_ofEPKc", "txt::kind_of(char const*)", "int", [("const char*", "Cstring")]; name = "kind_of"))
    push!(fns, _tv_fn("_ZN3txt7kind_ofESt17basic_string_viewIcSt11char_traitsIcEE",
                      "txt::kind_of(std::basic_string_view<char, std::char_traits<char> >)", "int", [(_TV_SV, _TV_SV)]; name = "kind_of"))
    push!(fns, _tv_fn("_ZN3txt4pickEi", "txt::pick(int*)", "int", [("int*", "Ptr{Cint}")]; name = "pick"))
    push!(fns, _tv_fn("_ZN3txt4pickEPKc", "txt::pick(char const*)", "int", [("const char*", "Cstring")]; name = "pick"))
    push!(fns, _tv_fn("_ZN3txt4pickESt17basic_string_viewIcSt11char_traitsIcEE",
                      "txt::pick(std::basic_string_view<char, std::char_traits<char> >)", "int", [(_TV_SV, _TV_SV)]; name = "pick"))
    quiet = _tv_fn("_ZN3txt5quietESt17basic_string_viewIcSt11char_traitsIcEEi",
                   "txt::quiet(std::basic_string_view<char, std::char_traits<char> >, int)", "int",
                   [(_TV_SV, _TV_SV), ("int", "Cint")]; name = "quiet")
    quiet["is_noexcept"] = true
    quiet["nounwind"] = true
    push!(fns, quiet)
    # References to strings: const (read), not const (the address).
    greeting = _tv_fn("_ZN3txt8greetingEv", "txt::greeting()", "int", Tuple{String,String}[]; name = "greeting")
    greeting["return_type"] = Dict{String,Any}("c_type" => "const $_TV_STR&", "julia_type" => "Ptr{Cvoid}")
    greeting["is_noexcept"] = true
    greeting["nounwind"] = true
    writable = _tv_fn("_ZN3txt8writableEv", "txt::writable()", "int", Tuple{String,String}[]; name = "writable")
    writable["return_type"] = Dict{String,Any}("c_type" => "$_TV_STR&", "julia_type" => "Ptr{Cvoid}")
    # ...and a const one whose `_ptr` name a function of the library has.
    label = _tv_fn("_ZN3txt5labelEv", "txt::label()", "int", Tuple{String,String}[]; name = "label")
    label["return_type"] = Dict{String,Any}("c_type" => "const $_TV_STR&", "julia_type" => "Ptr{Cvoid}")
    label_ptr = _tv_fn("_ZN3txt9label_ptrEv", "txt::label_ptr()", "int", Tuple{String,String}[]; name = "label_ptr")
    push!(fns, greeting, writable, label, label_ptr)

    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "txt"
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
    abi = merge(_TV_ABI, Dict{String,Any}(_TV_STR => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20",
                                                                      "string_layout" => strlay)))
    views = Dict{String,Any}(
        "View" => Dict{String,Any}("size" => 16, "align" => 8, "symbol" => "replibuild_own_view_2"),
        _TV_SV => Dict{String,Any}("size" => 16, "align" => 8, "symbol" => "replibuild_own_view_7"))
    meta(own) = merge(Dict{String,Any}("functions" => deepcopy(fns), "globals" => Dict{String,Any}(),
                                       "struct_definitions" => deepcopy(_TV_STRUCTS), "record_abi" => deepcopy(abi)),
                      own === nothing ? Dict{String,Any}() : Dict{String,Any}("ownership" => own))
    gen(own) = (res = _TV_W.generate_introspective_module_cpp(cfg, lib, meta(own), "Txt", _TV_W.create_type_registry(cfg), true);
                res isa Tuple ? String(first(res)) : String(res))
    code = gen(Dict{String,Any}("types" => Dict{String,Any}(), "skipped" => Any[], "views" => views))
    ex = Meta.parseall(code)
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)
    sig(name) = [String(m.captures[1]) for m in eachmatch(Regex("\nfunction " * name * "\\(([^\n]*)\\)(?:::\\w+)?\n"), code)]
    body(name) = (m = match(Regex("\nfunction " * name * "\\([^\n]*\n(.*?)\nend\n", "s"), code);
                  m === nothing ? "no function $name" : String(m.captures[1]))
    S = "basic_string_view_char_std_char_traits_char"

    @testset "a view by value and by reference" begin
        @test sig("view_length") == ["a1::Union{AbstractString, $S}"]
        b = body("view_length")
        @test occursin("_rb_t1 = RepliBuild.StdStrings.view_arg(a1, 16, LIBRARY_PATH, \"replibuild_own_view_7\", \"view_length\")", b)
        @test occursin("RepliBuild.StdStrings.view_value($S, _rb_t1)", b)
        # Held across the call with the string it points into; nothing to end.
        @test occursin("(GC.@preserve _rb_t1 RepliBuild.JITManager.invoke(", b)
        @test !occursin("finally", b) && !occursin("release!", b)
        @test sig("view_count")[1] == "a1::Union{AbstractString, Ref{$S}}, a2::Integer"
        @test occursin("RepliBuild.StdStrings.view_pointer(_rb_t1)", body("view_count"))
        @test occursin("RepliBuild.JITManager.pointer_arg(", body("view_count"))
        @test sig("own_view_first") == ["a1::Union{AbstractString, Ref{View}}"]
        @test sig("own_view_length") == ["a1::Union{AbstractString, View}"]
        @test occursin("\"replibuild_own_view_2\"", body("own_view_length"))
        # A function C++ declares noexcept takes the same body: one way to build a view.
        @test occursin("[Tier 2]", body("quiet")) && occursin("view_arg(a1, ", body("quiet"))
        @test occursin("Cint(a2)", body("quiet"))
    end

    @testset "a C string beside a view: the string goes where it went" begin
        # Two functions of one name that both take text. The view takes no
        # string there: it keeps its struct, and builds nothing.
        @test length(sig("kind_of")) == 2
        @test "a1::$S" in sig("kind_of")
        @test only(setdiff(sig("kind_of"), ["a1::$S"])) in ("a1::Any", "a1::Cstring")
        @test !occursin("view_arg", join(m.match for m in eachmatch(r"\nfunction kind_of\([^\n]*\n.*?\nend\n"s, code)))
        # Three of one name, an enum among them (pugixml's `append_child`):
        # the C string is told from the enum by a spelling that names
        # `AbstractString`, and the view beside it must not name it too.
        @test length(sig("pick")) == 3
        @test count(t -> occursin("AbstractString", t), sig("pick")) <= 1
        @test "a1::$S" in sig("pick")
        @test allunique(_TV_W._method_sig_keys(code))
    end

    @testset "which positions another overload takes text at" begin
        cct = (julia_type, c_type) -> julia_type          # the generator's own is a closure of its run
        text(c, ct) = c == "const char*" || startswith(c, "basic_string_view<char") || c == "const $_TV_STR&"
        pos(fs) = _TV_W._text_overload_positions(fs, cct, text)
        f(name, mangled, params; this = false) = (r = _tv_fn(mangled, "$name()", "int", params; name);
            this && pushfirst!(r["parameters"], Dict{String,Any}("name" => "this", "c_type" => "X*", "julia_type" => "Ptr{X}"));
            this && (r["is_method"] = true; r["class"] = "X"); r)
        cs = ("const char*", "Cstring"); sv = (_TV_SV, _TV_SV); n = ("int", "Cint"); st = ("const $_TV_STR&", "Ref{Any}")
        # A view alone takes the string; beside a C string or a std::string, neither position is the view's to take.
        @test isempty(pos(Any[f("a", "_a1", [sv])]))
        @test pos(Any[f("a", "_a1", [sv]), f("a", "_a2", [cs])]) == Dict("_a1" => Set([1]), "_a2" => Set([1]))
        @test pos(Any[f("a", "_a1", [sv]), f("a", "_a2", [st])]) == Dict("_a1" => Set([1]), "_a2" => Set([1]))
        # Another name, another number of parameters, another position, a scalar: no.
        @test isempty(pos(Any[f("a", "_a1", [sv]), f("b", "_b1", [cs])]))
        @test isempty(pos(Any[f("a", "_a1", [sv]), f("a", "_a2", [cs, n])]))
        @test isempty(pos(Any[f("a", "_a1", [sv, n]), f("a", "_a2", [n, cs])]))
        @test isempty(pos(Any[f("a", "_a1", [sv]), f("a", "_a2", [n])]))
        # Position by position.
        @test pos(Any[f("a", "_a1", [n, sv, sv]), f("a", "_a2", [n, cs, n])]) == Dict("_a1" => Set([2]), "_a2" => Set([2]))
        # A receiver the metadata lists is not a position: counted from the first argument.
        @test pos(Any[f("a", "_a1", [sv]; this = true), f("a", "_a2", [cs]; this = true)]) == Dict("_a1" => Set([2]), "_a2" => Set([2]))
        # One symbol listed twice is one function, alone or beside another.
        @test isempty(pos(Any[f("a", "_a1", [sv]), f("a", "_a1", [sv])]))
        @test isempty(pos(Any[f("a", "_a1", [sv]), f("a", "_a1", [sv]), f("a", "_a2", [n])]))
    end

    @testset "a const std::string& return" begin
        @test occursin("\nfunction greeting()::String\n", code)
        @test occursin("RepliBuild.StdStrings.read_string(ptr, RepliBuild.StdStrings.Reader(:pointer_length, 0, 8, ", body("greeting"))
        @test occursin("\nfunction greeting_ptr()\n", code)
        @test occursin("[Tier 2]", body("greeting"))                     # noexcept, and still the thunk
        @test occursin(r"export [^\n]*\bgreeting_ptr\b", code) || occursin("greeting_ptr", split(code, "export")[end])
        # The library's own `label_ptr` keeps its name: `label` is read, and
        # has no sibling.
        @test occursin("\nfunction label()::String\n", code)
        @test length(collect(eachmatch(r"\nfunction label_ptr\(", code))) == 1
        @test occursin("-> Cint", split(code, "\nfunction label_ptr(")[1][end-400:end])
        @test allunique(_TV_W._method_sig_keys(code))
        # Not const: the address, as before, and no sibling.
        @test !occursin("\nfunction writable()::String\n", code)
        @test !occursin("writable_ptr", code)
        @test !occursin("read_string", body("writable"))
    end

    @testset "with no answer from the compiler, the wrapper is what it was" begin
        # Metadata from before the question was asked, and a build whose
        # compiler said no: the same text, with no string taken anywhere.
        old = gen(nothing)
        asked = gen(Dict{String,Any}("types" => Dict{String,Any}(), "skipped" => Any[]))
        for c in (old, asked)
            @test !occursin("view_arg", c) && !occursin("Union{AbstractString, $S}", c)
            @test occursin("\nfunction view_length(a1::$S)\n", c)
            @test occursin("\nfunction own_view_first(a1::Ref{View})\n", c) || occursin("\nfunction own_view_first(a1::Any)\n", c)
        end
        # Only the functions with a view differ between the two wrappers.
        methods_of(text) = (d = Dict{String,Set{String}}();
                            for m in eachmatch(r"\nfunction (\w+)\([^\n]*\n.*?\nend\n"s, text)
                                push!(get!(() -> Set{String}(), d, String(m.captures[1])), String(m.match))
                            end; d)
        changed(a, b) = (da = methods_of(a); db = methods_of(b);
                         Set(n for n in union(keys(da), keys(db)) if get(da, n, nothing) != get(db, n, nothing)))
        @test changed(code, asked) == Set(["view_length", "view_count", "own_view_first", "own_view_length", "quiet"])
    end

    @testset "negative check: the plan neutered is the old wrapper" begin
        @eval _TV_W _view_param_plan(::AbstractString, ::AbstractString, structs, record_abi; kw...) = nothing
        try
            res = Base.invokelatest(_TV_W.generate_introspective_module_cpp, cfg, lib,
                                    meta(Dict{String,Any}("types" => Dict{String,Any}(), "skipped" => Any[], "views" => views)),
                                    "Txt", _TV_W.create_type_registry(cfg), true)
            neutered = res isa Tuple ? String(first(res)) : String(res)
            @test !occursin("view_arg", neutered)
            @test occursin("\nfunction view_length(a1::$S)\n", neutered)
        finally
            src = read(joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", "GeneratorCpp.jl"), String)
            m = match(r"\nfunction _view_param_plan\(.*?\n    return \(key = [^\n]*\nend\n"s, src)
            Base.include_string(_TV_W, String(m.match))
        end
        @test Base.invokelatest(_TV_W._view_param_plan, "const View&", "Ref{View}", _TV_STRUCTS, _TV_ABI;
                                own_views = views) isa NamedTuple
    end
end

# ── A view C++ hands to Julia (2026-12-23) ───────────────────────────────────

# A function that returns `ret`, of the Julia type `jt`.
_tv_ret(name, mangled, ret, jt, params = Tuple{String,String}[]; kw...) =
    (f = _tv_fn(mangled, "txt::$name(" * join(first.(params), ", ") * ")", "int", params; name);
     f["return_type"] = Dict{String,Any}("c_type" => ret, "julia_type" => jt);
     merge!(f, Dict{String,Any}(String(k) => v for (k, v) in kw)))
const _TV_SVJ = "basic_string_view_char_std_char_traits_char"

@testset "a returned view is asked about like a taken one" begin
    plan(fs; structs = _TV_STRUCTS, abi = _TV_ABI) = _TV_OU.plan(Any[fs...], structs, abi)["candidates"]
    c = plan([_tv_ret("word", "_ZN3txt4wordEv", _TV_SV, _TV_SV), _tv_ret("own", "_ZN3txt3ownEv", "const View&", "Ptr{View}")])
    @test sort!(unique(String[x["key"] for x in c])) == ["View", _TV_SV]
    @test all(x -> _TV_OU.row_kind(x) === :view && get(x, "view_only", false) == true, c)
    # By the function that returns it, a reference cut in the line, and by its own name.
    @test Set(x["expr"] for x in c if x["key"] == _TV_SV) ==
          Set(["decltype(replibuild_force::own_args<>::m(&txt::word))", "std::$_TV_SV"])
    @test Set(x["expr"] for x in c if x["key"] == "View") ==
          Set(["typename std::remove_cv<typename std::remove_reference<decltype(replibuild_force::own_args<>::m(&txt::own))>::type>::type",
               "txt::View"])
    # Not one the caller may write through, not an address, not wide characters.
    @test isempty(plan([_tv_ret("a", "_ZN3txt1aEv", "View&", "Ptr{View}"), _tv_ret("b", "_ZN3txt1bEv", "const View*", "Ptr{View}"),
                        _tv_ret("w", "_ZN3txt1wEv", "basic_string_view<wchar_t, std::char_traits<wchar_t> >", "Any")]))
    # A name with no traits is not the standard view's, and nothing guesses it is.
    fmt = plan([_tv_fn("_Z1fRKN3fmt17basic_string_viewIcEE", "f(...)", "int", [("const basic_string_view<char>&", "Ref{Any}")])];
               structs = Dict{String,Any}(), abi = Dict{String,Any}())
    @test !any(x -> startswith(x["expr"], "std::"), fmt)
end

@testset "a member that is a view of characters" begin
    kind(c; nontrivial = false) = _TV_OU.member_kind(c, _TV_ABI; nontrivial, demangle = _ -> nothing)
    @test kind(_TV_SV) == (:view, _TV_SV) && kind("const $_TV_SV") == (:view, _TV_SV) && kind("View") == (:view, "View")
    @test kind("$_TV_SV*") === nothing && kind("View[2]") === nothing && kind("Entry") === nothing
    # What C++ does not copy as its bytes owns something: no view.
    @test kind("View"; nontrivial = true) === nothing

    holder(m...) = Dict{String,Any}("kind" => "struct", "byte_size" => "0x20", "scope" => "txt", "members" => Any[m...])
    member(name, ct, off, scope) = Dict{String,Any}("name" => name, "c_type" => ct, "julia_type" => ct, "offset" => off, "size" => 16,
                                                    "type_scope" => scope)
    structs = merge(_TV_STRUCTS, Dict{String,Any}("Msg" => holder(member("payload", _TV_SV, "0x0", "std"), member("tag", "View", "0x10", "txt"))))
    # A type a function names shares its row; one only a member has gets one of its own.
    cands = _TV_OU.plan(Any[_tv_ret("own", "_ZN3txt3ownEv", "View", "View")], structs, _TV_ABI)["candidates"]
    @test all(c -> get(c, "member", false) == true && _TV_OU.row_kind(c) === :view, cands)
    only_member = only(c for c in cands if get(c, "member_only", false) == true)
    @test only_member["key"] == "member $_TV_SV" && only_member["expr"] == "std::$_TV_SV"
    @test all(c -> c["key"] == "View", filter(c -> c !== only_member, cands)) && length(cands) > 1
    # A view is not written, so a member adds no function to its row.
    @test _TV_OU.row_helpers(only_member) == ("end", "copy", "move", "view", "viewread")

    # Its answer is filed for members, and never where a call would find it.
    row = merge(only_member, Dict{String,Any}("id" => 4, "flags" => 14, "size" => 16, "align" => 8, "view_is" => true))
    md = _TV_OU.metadata(Dict{String,Any}("rows" => Any[row], "skipped" => Any[]), structs, _TV_ABI)
    @test !haskey(md, "views") && isempty(md["types"])
    e = md["members"]["types"][_TV_SV]
    @test (e["how"], e["read_symbol"], e["version"], e["size"], e["scope"]) == ("view", "replibuild_own_viewread_4", 2, 16, "std")

    # The form the wrapper names for it, with the struct a path goes on through, where there is one.
    ctx(vs) = _TV_W._ContainerContext(Dict{String,Any}(), Dict{String,Any}(), Dict{String,Any}(), Dict{String,Any}(), structs, vs,
                                      (_, _) -> nothing, Dict{Int,Any}(), Dict{Int,Any}())
    form(e; vs = _ -> true) = _TV_W._member_form(_TV_SV, e, ctx(vs), _TV_ABI; pointee_struct = _ -> nothing)
    @test startswith(form(e)[1], "RepliBuild.CxxMembers.Characters{$_TV_SVJ}(") && occursin("viewread_4", form(e)[1])
    @test startswith(form(e; vs = _ -> false)[1], "RepliBuild.CxxMembers.Characters{Cvoid}(")
    @test form(merge(e, Dict{String,Any}("version" => 99)))[1] === nothing
    a = RepliBuild.CxxMembers.Characters{Tuple{Int}}("View", RepliBuild.CxxMembers.Routine("x", "y"))
    err = try RepliBuild.CxxMembers.write_member!(a, C_NULL, "s", Int, :payload); nothing catch e; e end
    @test err isa ArgumentError && occursin("cannot be written: it is a view of characters", err.msg)
end

# What a unit's reader does, for a view that is a pointer and a count.
function _tv_reader(o::Ptr{Cvoid}, p::Ptr{Ptr{UInt8}}, n::Ptr{Csize_t})::Cint
    v = unsafe_load(Ptr{Tuple{Ptr{UInt8},Csize_t}}(o))
    v[2] == 99 && return Cint(1)
    unsafe_store!(p, v[1]); unsafe_store!(n, v[2])
    return Cint(0)
end

@testset "the runtime reads one" begin
    reader = @cfunction(_tv_reader, Cint, (Ptr{Cvoid}, Ptr{Ptr{UInt8}}, Ptr{Csize_t}))
    read(p, n) = (v = Ref((Ptr{UInt8}(p), Csize_t(n))); GC.@preserve v _TV_SS.read_view(Base.unsafe_convert(Ptr{Cvoid}, v), reader, "f"))
    s = "a\0b, and more"
    GC.@preserve s begin
        @test read(pointer(s), sizeof(s)) == s                      # every byte, a NUL among them
        @test read(pointer(s), 3) == "a\0b"                         # its own length
        @test read(pointer(s), 0) == "" && read(C_NULL, 0) == ""
        @test_throws "points at none" read(C_NULL, 4)
        @test_throws "threw a C++ exception" read(pointer(s), 99)
    end
    lib = Base.Libc.Libdl.dlpath(Base.Libc.Libdl.dlopen(Base.libllvm_path()))
    @test_throws "null reference" _TV_SS.read_view(C_NULL, lib, "no_such", "f")
    @test_throws "not from the same build" _TV_SS.read_view_value((1, 2), 16, lib, "no_such", "f")
    @test_throws "is not the 16 bytes" _TV_SS.read_view_value(1, 16, lib, "no_such", "f")
end

@testset "the wrapper: a view returned" begin
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "txt"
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
    lib = abspath(first(filter(p -> occursin("libjulia", basename(p)), Base.Libc.Libdl.dllist())))
    quiet = (is_noexcept = true, nounwind = true)
    fns = Any[
        _tv_ret("word", "_ZN3txt4wordEi", _TV_SV, _TV_SV, [("int", "Cint")]),
        _tv_ret("word_quiet", "_ZN3txt10word_quietEv", "View", "View"; quiet...),
        _tv_ret("kept", "_ZN3txt4keptEv", "const $_TV_SV&", "Ptr{Cvoid}"; quiet...),
        _tv_ret("trimmed", "_ZN3txt7trimmedESt17basic_string_viewIcSt11char_traitsIcEE", _TV_SV, _TV_SV, [(_TV_SV, _TV_SV)]),
        _tv_ret("title", "_ZN3txt5titleEv", _TV_SV, _TV_SV),
        _tv_ret("title_struct", "_ZN3txt12title_structEv", "int", "Cint"),
        _tv_ret("home", "_ZN3txt4homeEv", "const View&", "Ptr{View}"),
        _tv_ret("home_ptr", "_ZN3txt8home_ptrEv", "int", "Cint"),
        # One name: a C string, with its `_ptr`, beside a view, with its `_struct`.
        _tv_ret("label", "_ZN3txt5labelEi", _TV_SV, _TV_SV, [("int", "Cint")]),
        _tv_ret("label", "_ZN3txt5labelEd", "const char*", "Cstring", [("double", "Cdouble")]),
        # Not one: an address, a reference the caller may write through.
        _tv_ret("where", "_ZN3txt5whereEv", "const View*", "Ptr{View}"),
        _tv_ret("open", "_ZN3txt4openEv", "View&", "Ptr{View}")]
    entry(n; v2 = true) = merge(Dict{String,Any}("size" => 16, "align" => 8, "symbol" => "replibuild_own_view_$n"),
                                v2 ? Dict{String,Any}("version" => 2, "read_symbol" => "replibuild_own_viewread_$n") : Dict{String,Any}())
    views(; kw...) = Dict{String,Any}("View" => entry(2; kw...), _TV_SV => entry(7; kw...))
    function gen(v)
        meta = Dict{String,Any}("functions" => deepcopy(fns), "globals" => Dict{String,Any}(),
                                "struct_definitions" => deepcopy(_TV_STRUCTS), "record_abi" => deepcopy(_TV_ABI),
                                "ownership" => merge(Dict{String,Any}("types" => Dict{String,Any}(), "skipped" => Any[]),
                                                     v === nothing ? Dict{String,Any}() : Dict{String,Any}("views" => v)))
        res = redirect_stdout(devnull) do
            Base.invokelatest(_TV_W.generate_introspective_module_cpp, cfg, lib, meta, "Txt", _TV_W.create_type_registry(cfg), true)
        end
        return res isa Tuple ? String(first(res)) : String(res)
    end
    defs(code) = [String(m.captures[1]) for m in eachmatch(r"\nfunction ([^\n]*)\n", code)]
    body(code, head) = String(split(split(code, "\nfunction $head\n")[2], "\nend\n")[1])
    code = gen(views())
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(code).args)
    @test allunique(_TV_W._method_sig_keys(code))

    @testset "a String, and what came before under a name of its own" begin
        for h in ("word(a1::Integer)::String", "word_struct(a1::Integer)", "word_quiet()::String", "word_quiet_struct()",
                  "kept()::String", "kept_ptr()")
            @test (h, count(==(h), defs(code))) == (h, 1)
        end
        exported = Set(String(m.match) for l in split(code, '\n') if startswith(l, "export ") for m in eachmatch(r"\w+", l))
        @test issubset(["word", "word_struct", "word_quiet_struct", "kept_ptr"], exported)
        @test occursin("StdStrings.read_view_value(RepliBuild.JITManager.invoke(", body(code, "word(a1::Integer)::String"))
        @test occursin("16, LIBRARY_PATH, \"replibuild_own_viewread_7\", \"word\")", body(code, "word(a1::Integer)::String"))
        @test occursin("\"replibuild_own_viewread_2\"", body(code, "word_quiet()::String"))
        @test occursin("StdStrings.read_view(Base.convert(Ptr{Cvoid}, ", body(code, "kept()::String"))
        # Which call is made does not decide it: a noexcept function takes its thunk too.
        @test all(h -> occursin("[Tier 2]", body(code, h)), ("word_quiet()::String", "kept()::String"))
        # The sibling is what the function was.
        @test !occursin("read_view", body(code, "word_struct(a1::Integer)") * body(code, "kept_ptr()"))
    end
    @testset "read while what it may be over is held" begin
        b = body(code, only(d for d in defs(code) if startswith(d, "trimmed(")))
        @test occursin("(GC.@preserve _rb_t1 GC.@preserve a1 RepliBuild.StdStrings.read_view_value(", b)
    end
    @testset "names" begin
        # The library's own function of the sibling's name keeps it.
        @test count(d -> startswith(d, "title_struct("), defs(code)) == 1 && count(d -> startswith(d, "home_ptr("), defs(code)) == 1
        @test occursin("not offered as `title_struct`", body(code, "title()::String"))
        @test occursin("not offered as `home_ptr`", body(code, "home()::String"))
        @test count(d -> startswith(d, "label("), defs(code)) == 2
        @test count(d -> startswith(d, "label_struct("), defs(code)) == 1 && count(d -> startswith(d, "label_ptr("), defs(code)) == 1
        @test "where_struct()" ∉ defs(code) && !any(d -> occursin("::String", d) && (startswith(d, "where") || startswith(d, "open")), defs(code))
    end

    old = gen(nothing)
    drop(code) = join(filter(l -> !occursin("this returns is a view of characters", l), split(code, '\n')), '\n')
    stamp(code) = replace(code, r"(# Generated:|\"generated_at\" =>)[^\n]*" => "")
    @testset "a library with no reader keeps the struct, and says so" begin
        first_convention = gen(views(v2 = false))
        @test !occursin("read_view", first_convention) && !occursin("word_struct(", first_convention)
        notes = count(l -> occursin("Run RepliBuild.build and RepliBuild.wrap again.", l) && occursin("is a view of characters", l),
                      split(first_convention, '\n'))
        @test notes == 7                                   # word, word_quiet, kept, trimmed, title, home, label(int)
        # Nothing else of a function that takes none moved.
        for d in ("word", "word_quiet", "kept", "title", "home")
            h = only(x for x in defs(old) if startswith(x, d * "("))
            @test h in defs(first_convention) && strip(drop(body(first_convention, h))) == strip(body(old, h))
        end
    end
    @testset "a convention this RepliBuild does not serve is not acted on" begin
        later = Dict{String,Any}(k => merge(v, Dict{String,Any}("version" => 99)) for (k, v) in views())
        @test stamp(gen(later)) == stamp(old)
        @test !occursin("read_view", old) && !occursin("view_arg", old)
    end
    @testset "negative check: the plan neutered is the old wrapper" begin
        @eval _TV_W _text_view_return_plan(::AbstractString, ::AbstractString, structs, record_abi; kw...) = nothing
        neutered = try gen(views()) finally
            src = read(joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", "ViewsCpp.jl"), String)
            Base.include_string(_TV_W, String(match(r"\nfunction _text_view_return_plan\(.*?\nend\n"s, src).match))
        end
        @test !occursin("read_view", neutered) && !occursin("word_struct", neutered)
        @test occursin("word_struct", gen(views()))
    end
end
