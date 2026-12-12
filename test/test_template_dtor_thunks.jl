#!/usr/bin/env julia
# test/test_template_dtor_thunks.jl — a library class template listed in
# [types] templates gets each member thunked once (2026-12-11).
#
# `_stl_methods_from_nm` took any [types] templates entry for a container, so
# a library class template listed there (concurrencpp's `lazy_result<bool>`,
# spdlog's `callback_sink<std::mutex>`, yaml-cpp's `iterator_base<…>`) got an
# STL method table: its destructor, and any member named like a container's
# (`count()`), were thunked by the STL pass AND by the function-thunk pass,
# which thunks every library function the wrapper binds. MLIR refuses a module
# that defines one symbol twice ("redefinition of symbol named …"), so every
# thunk of the library failed: 530 of concurrencpp's 609 functions.
#
# Three parts, each checked here with no toolchain:
#   * only a container of `_STL_TABLE_CONTAINERS` gets a table;
#   * the STL pass leaves out a method another pass of the module wrote
#     (metadata built before the first part still has such tables);
#   * a module that defines one function symbol twice is refused by name
#     before the JIT or the AOT stage parses it (`duplicate_symbols`).
# The live half is test_template_dtor_thunks_live.jl.
#
# Negative checks: drop the `_is_stl_table_entry(t) || continue` line in
# `_stl_methods_from_nm` and the first testset fails; drop the `declared`
# skip in `generate_stl_thunks` and the second fails (the module has
# `_ZN2tb3BoxIiED1Ev` twice); make `duplicate_symbols` return `String[]` and
# the third fails.

using Test
using RepliBuild

const _TD_C = RepliBuild.Compiler
const _TD_J = RepliBuild.JLCSIRGenerator
const _TD_JM = RepliBuild.JITManager
const _TD_STL = _TD_J.STLContainerGen

const _TD_EMPTY_VT = RepliBuild.DWARFParser.VtableInfo(Dict{String,RepliBuild.DWARFParser.ClassInfo}(),
                                                       Dict{String,UInt64}(), Dict{String,UInt64}())

# A method row as the build writes one for a member of `tb::Box<int>`.
function _td_method(mangled, demangled, name, ret_c, ret_j, size; is_const = false)
    Dict{String,Any}(
        "class" => "tb::Box<int>", "demangled" => demangled, "exported" => true,
        "has_object_pointer" => true, "is_method" => true, "is_noexcept" => false,
        "is_vararg" => false, "mangled" => mangled, "name" => name, "nounwind" => false,
        "parameters" => Any[Dict{String,Any}("c_type" => (is_const ? "const Box<int>*" : "Box<int>*"),
                                             "julia_type" => "Ptr{Box<int>}", "name" => "this", "position" => 0)],
        "parameters_source" => "dwarf",
        "return_type" => Dict{String,Any}("c_type" => ret_c, "julia_type" => ret_j, "size" => size),
        "return_type_source" => "dwarf")
end

const _TD_DTOR = "_ZN2tb3BoxIiED1Ev"
const _TD_COUNT = "_ZNK2tb3BoxIiE5countEv"
const _TD_SIZE = "_ZNK2tb3BoxIiE4sizeEv"
const _TD_VSIZE = "_ZNKSt6vectorIiSaIiEE4sizeEv"

const _TD_FUNCTIONS = Any[
    _td_method(_TD_DTOR, "tb::Box<int>::~Box()", "~Box", "void", "Cvoid", 0),
    _td_method(_TD_COUNT, "tb::Box<int>::count() const", "count", "int", "Cint", 4; is_const = true),
]

stl_entry(mangled, method) = Dict{String,Any}("mangled" => mangled, "method" => method, "is_const" => false)

# The table a build before the fix wrote: the class template as a container,
# beside a real one. `size()` has no function row, so only the STL pass has it.
const _TD_STALE_STL = Dict{String,Any}(
    "tb::Box<int>" => Any[stl_entry(_TD_DTOR, "destructor"), stl_entry(_TD_COUNT, "count"),
                          stl_entry(_TD_SIZE, "size")],
    "std::vector<int>" => Any[stl_entry(_TD_VSIZE, "size")])

const _TD_METADATA = Dict{String,Any}("language" => "c++", "functions" => _TD_FUNCTIONS,
                                      "struct_definitions" => Dict{String,Any}(),
                                      "stl_methods" => _TD_STALE_STL)

# Definitions and declarations of `sym` in a module text.
_td_defs(ir, sym) = count(m -> m.captures[1] == sym,
                          eachmatch(r"^[ \t]*(?:func\.func(?: private)?|llvm\.func) @([^\s(]+)\("m, ir))

@testset "A [types] templates class's members are thunked once" begin
    @testset "only a container the STL table knows gets a table" begin
        # nm-shaped listings, one line each, mangled and demangled in the same
        # order: the class template's members and the vector's, both listed.
        rows = [("0000000000001000", "W", _TD_DTOR, "tb::Box<int>::~Box()"),
                ("0000000000001010", "W", _TD_COUNT, "tb::Box<int>::count() const"),
                ("0000000000001020", "W", _TD_SIZE, "tb::Box<int>::size() const"),
                ("0000000000001030", "W", _TD_VSIZE, "std::vector<int, std::allocator<int> >::size() const")]
        mangled = join([string(a, " ", t, " ", m) for (a, t, m, _) in rows], "\n")
        demangled = join([string(a, " ", t, " ", d) for (a, t, _, d) in rows], "\n")
        tmpl = ["tb::Box<int>", "std::vector<int>"]
        (table, unbindable) = _TD_C._stl_methods_from_nm(mangled, demangled, tmpl; runtime = nothing)
        @test isempty(unbindable)
        @test sort!(collect(keys(table))) == ["std::vector<int>"]
        @test [m["mangled"] for m in table["std::vector<int>"]] == [_TD_VSIZE]
        # The class template is named, as an entry with no table always was.
        gaps = _TD_C._stl_table_gaps(tmpl, table)
        @test [g[1] for g in gaps] == ["tb::Box<int>"]
        @test occursin("not a container the STL table knows", gaps[1][2])
        # Every spelling of a known container is still an entry.
        @test all(_TD_C._is_stl_table_entry, ["std::string", "std::basic_string<char>", "std::vector<int>",
                                              "std::map<int, int>", "std::unordered_map<int, int>"])
        @test !any(_TD_C._is_stl_table_entry, ["tb::Box<int>", "fmt::basic_memory_buffer<char>",
                                               "std::optional<int>", "vector<int>"])
    end

    @testset "the STL pass leaves out what another pass of the module wrote" begin
        # Metadata written before the first fix: the function pass thunks the
        # destructor and `count()`, and the STL table names them too.
        ir = _TD_J.generate_jlcs_ir(_TD_EMPTY_VT, _TD_METADATA; abi = :sysv)
        @test _TD_J.duplicate_symbols(ir) == String[]
        for s in (_TD_DTOR, _TD_COUNT, _TD_SIZE, _TD_VSIZE)
            @test (s, _td_defs(ir, s), _td_defs(ir, s * "_thunk")) == (s, 1, 1)
        end
        # The destructor's and `count()`'s thunks are the function pass's: the
        # STL pass would have given `count` a parameter it does not take.
        @test !occursin("func.func private @$(_TD_COUNT)(!llvm.ptr, !llvm.ptr)", ir)
        @test _TD_J.undeclared_callees(ir) == String[]
        # A manifest that binds neither: the STL pass is then the only one to
        # write them, once.
        only_vec = _TD_J.generate_jlcs_ir(_TD_EMPTY_VT, _TD_METADATA; needed_symbols = Set{String}(), abi = :sysv)
        @test _TD_J.duplicate_symbols(only_vec) == String[]
        @test (_td_defs(only_vec, _TD_DTOR), _td_defs(only_vec, _TD_VSIZE)) == (1, 1)

        # The pass itself: a symbol, or its thunk, already in the module is skipped whole.
        stl = Dict{String,Any}("tb::Box<int>" => Any[stl_entry(_TD_DTOR, "destructor"), stl_entry(_TD_SIZE, "size")])
        @test _td_defs(_TD_STL.generate_stl_thunks(stl), _TD_DTOR) == 1
        @test _td_defs(_TD_STL.generate_stl_thunks(stl; declared = Set([_TD_DTOR])), _TD_DTOR) == 0
        thunk_only = _TD_STL.generate_stl_thunks(stl; declared = Set([_TD_DTOR * "_thunk"]))
        @test (_td_defs(thunk_only, _TD_DTOR), _td_defs(thunk_only, _TD_DTOR * "_thunk")) == (0, 0)
        @test _td_defs(thunk_only, _TD_SIZE) == 1
    end

    @testset "a module that defines one symbol twice is refused by name" begin
        twice = """
        module {
          llvm.func @__gxx_personality_v0(...) -> i32
        // func.func private @$(_TD_SIZE)(!llvm.ptr) -> i64   (a comment is not a definition)
        func.func private @$(_TD_DTOR)(!llvm.ptr)
        func.func @$(_TD_DTOR)_thunk(%args_ptr: !llvm.ptr) attributes { llvm.emit_c_interface } {
          return
        }
        func.func private @$(_TD_SIZE)(!llvm.ptr) -> i64
        func.func private @$(_TD_DTOR)(!llvm.ptr)
        func.func @$(_TD_DTOR)_thunk(%args_ptr: !llvm.ptr) attributes { llvm.emit_c_interface } {
          return
        }
          llvm.func @__gxx_personality_v0(...) -> i32
        }
        """
        @test _TD_J.duplicate_symbols(twice) == sort!([_TD_DTOR, _TD_DTOR * "_thunk", "__gxx_personality_v0"])
        @test _TD_J.module_symbols(twice) == Set([_TD_DTOR, _TD_DTOR * "_thunk", _TD_SIZE, "__gxx_personality_v0"])
        err = try
            _TD_JM._assert_symbols_unique(twice, "libtb.so")
            ""
        catch e
            sprint(showerror, e)
        end
        @test occursin("libtb.so", err) && occursin(_TD_DTOR, err) && occursin("more than once", err)
        # The same module with the second copy of each taken out.
        cut = findlast("func.func private @$(_TD_DTOR)(", twice)
        once = twice[1:prevind(twice, first(cut))] * "}\n"
        @test _td_defs(once, _TD_DTOR) == 1 && _td_defs(once, _TD_SIZE) == 1
        @test _TD_J.duplicate_symbols(once) == String[]
        @test _TD_JM._assert_symbols_unique(once, "libtb.so") === nothing
    end
end
