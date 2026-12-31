# =============================================================================
# Containers a library names only through a pointer (2026-12-31; the Hub's re2)
#
# Which pointer parameters the build asks the compiler about so that the module has a
# maker (`FunctionGen.pointed_container`, `OwnershipUnit.plan`), and a call by name in a
# process with a thunks library and no JIT (`JITManager._aot_lookup`), which is how a
# `create_std_…` factory finds its thunks. No toolchain; the live half is
# test_pointed_containers_live.jl.
#
# Negative checks (2026-12-31), each undone:
#   * the loop over `behind` in `OwnershipUnit.plan` made empty: 3 of the 6 checks of "the
#     build asks about one" fail;
#   * `_aot_lookup` answering with `C_NULL`: 2 of the 6 of "a call by name" fail.
# =============================================================================

using Test
using RepliBuild
import Libdl

const _PC_FG = RepliBuild.JLCSIRGenerator.FunctionGen
const _PC_OU = RepliBuild.OwnershipUnit
const _PC_JM = RepliBuild.JITManager
const _PC_STR = "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >"
const _PC_VEC = "vector<$_PC_STR, std::allocator<$_PC_STR > >"

_pc_fn(mangled, dem, c_type) = Dict{String,Any}(
    "name" => "f", "mangled" => mangled, "demangled" => dem, "class" => "", "is_method" => false,
    "return_type" => Dict{String,Any}("c_type" => "void", "julia_type" => "Cvoid"),
    "parameters" => Any[Dict{String,Any}("name" => "out", "c_type" => c_type, "julia_type" => "Ptr{Cvoid}")])
_pc_plan(fns...) = _PC_OU.plan(Any[fns...], Dict{String,Any}(), Dict{String,Any}(); demangle = _ -> nothing)["candidates"]

@testset "which pointers name a container" begin
    key = _PC_FG.pointed_container
    @test key("$_PC_VEC*") == key("const $_PC_VEC*") == key("$_PC_VEC *const") == _PC_VEC
    @test key("map<int, int>*") == "map<int, int>" && key("const set<int> *") == "set<int>"
    # Not one pointer to one container, and what has no maker.
    for c in ("$_PC_VEC", "$_PC_VEC&", "$_PC_VEC**", "$_PC_VEC*&", "int*", "void*", "Bag*", "vector<int*>",
              "void (*)(vector<int>*)", "optional<int>*", "variant<int, double>*", "pair<int, int>*", "shared_ptr<int>*", "")
        @test key(c) === nothing
    end
end

@testset "the build asks about one a pointer alone names" begin
    by_ptr = _pc_fn("_Za", "lib::words(std::vector<$_PC_STR, std::allocator<$_PC_STR > >*)", "$_PC_VEC*")
    rows = _pc_plan(by_ptr)
    @test !isempty(rows) && all(r -> r["key"] == _PC_VEC && r["array"] && r["array_only"] && r["array_key"] == _PC_VEC, rows)
    # Written as the type itself: neither the pointer nor a `const` is left on it.
    @test all(r -> r["expr"] == "std::$_PC_VEC", rows)
    @test all(r -> "<vector>" in r["headers"], rows)
    const_ptr = _pc_fn("_Zb", "lib::count(std::vector<$_PC_STR, std::allocator<$_PC_STR > > const*)", "const $_PC_VEC*")
    @test Set(r["expr"] for r in _pc_plan(const_ptr)) == Set(["std::$_PC_VEC"])
    m = _pc_plan(_pc_fn("_Zc", "lib::tally(std::map<int, int>*)", "map<int, int>*"))
    @test !isempty(m) && all(r -> r["container"] && r["container_only"] && r["expr"] == "std::map<int, int>", m)
    # One a reference names has the rows it had, whichever function comes first.
    by_ref = _pc_fn("_Zz", "lib::total(std::vector<$_PC_STR, std::allocator<$_PC_STR > > const&)", "const $_PC_VEC&")
    @test _pc_plan(by_ptr, by_ref) == _pc_plan(by_ref)
end

@testset "a call by name where the only thunks are compiled ahead of time" begin
    lib = Libdl.dlopen(Libdl.dlpath("libjulia"))         # any open library stands for a thunks library
    had = copy(_PC_JM._AOT_LIBRARIES)
    ready = @atomic _PC_JM.GLOBAL_JIT.initialized
    try
        empty!(_PC_JM._AOT_LIBRARIES)
        ready || @test_throws "JIT not initialized" _PC_JM._no_engine()
        @test _PC_JM._aot_lookup("jl_ver_major") == C_NULL
        push!(_PC_JM._AOT_LIBRARIES, lib)
        @test _PC_JM._no_engine() === nothing
        @test _PC_JM._aot_lookup("jl_ver_major") == Libdl.dlsym(lib, "jl_ver_major")
        # The one lookup every call by name goes through; a name nobody has is its error.
        @test _PC_JM._lookup_cached("jl_ver_major") == Libdl.dlsym(lib, "jl_ver_major")
        @test_throws "Symbol not found: _mlir_ciface_no_such_thunk" _PC_JM._lookup_cached("_mlir_ciface_no_such_thunk")
    finally
        append!(empty!(_PC_JM._AOT_LIBRARIES), had)
        lock(_PC_JM.GLOBAL_JIT.lock) do
            @atomic _PC_JM.GLOBAL_JIT.compiled_symbols =
                filter(p -> p.first != "jl_ver_major", @atomic(_PC_JM.GLOBAL_JIT.compiled_symbols))
        end
    end
end
