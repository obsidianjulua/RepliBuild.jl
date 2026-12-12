# =============================================================================
# A member returning std::vector<T>::iterator by value, live (2026-12-11)
#
# toml++'s `path::begin() noexcept` returns `std::vector<path_component>::iterator`,
# which libstdc++ spells `__normal_iterator<path_component *, …>`: a record of
# one pointer, laid out in the metadata as a toolchain record. The plain-call
# path read the `*` in its template arguments as the return's declarator, so
# neither the struct return nor the trap for an unnameable one fired: the call
# declared `Any` as its return and the wrap refused the whole module
# (`_assert_no_any_ccall_return`). The declarator test now reads outside the
# template arguments (`Wrapper._aggregate_return_spelling`).
#
# iterator_return_test's iterators are returned by plain calls (noexcept) and
# by thunks (not), passed back by value to functions that dereference them,
# in a child. A `Cursor<Item *>` of the same shape with a copy constructor of
# its own is the other answer C++ gives an 8-byte record: a hidden pointer, so
# its noexcept function still takes the thunk. Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const ITER_DIR = joinpath(@__DIR__, "iterator_return_test")

if requires("std::vector<T>::iterator returned by value, live", :libJLCS, :clangxx)
@testset "std::vector<T>::iterator returned by value, live" begin
    toml_path = joinpath(ITER_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "iterator_return"
    root = "$(escape_string(ITER_DIR))"

    [compile]
    flags = ["-O2", "-fPIC", "-std=c++17"]
    source_files = ["$(escape_string(joinpath(ITER_DIR, "src", "iter.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(ITER_DIR, "src")))"]

    [link]
    enable_lto = false
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"
    shim_headers = ["iter.hpp"]

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml_path)
    # The wrap is the test's first claim: before the fix it refused the module.
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)

    # Every iterator return names the emitted record, on both paths.
    body(name) = (m = match(Regex("^function $(name)\\(.*?^end\$", "ms"), code); m === nothing ? "" : m.match)
    it_struct = r"_normal_iterator_vit_Item_star_std_vector_vit_Item_std_allocator_vit_Item\b"
    for (fn, path) in (("vit_Bag_begin", "ccall"), ("vit_Bag_end", "ccall"), ("vit_next_item", "ccall"),
                       ("vit_Bag_first", "invoke"), ("vit_Bag_last", "invoke"))
        b = body(fn)
        @test (fn, occursin(path, b)) == (fn, true)
        @test (fn, occursin(it_struct, b)) == (fn, true)
        @test (fn, occursin("Safety Trap", b)) == (fn, false)
    end
    @test occursin(r"_normal_iterator_const_vit_Item_star_std_vector_vit_Item_std_allocator_vit_Item\b",
                   body("vit_Bag_cbegin"))
    @test !occursin(r"ccall\(\([^)]*\)\s*,\s*Any\s*,", code)
    # A cursor with a copy constructor of its own is returned through a hidden
    # pointer: noexcept or not, its thunk builds it in the caller's buffer.
    @test occursin("_thunk_inplace", body("vit_Bag_cursor"))
    @test !occursin("ccall", body("vit_Bag_cursor"))

    r = run_isolated(`$(joinpath(ITER_DIR, "probe_iterators.jl")) $wrapper`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    names = ["begin_plain_call", "end_plain_call", "first_through_thunk", "last_through_thunk",
             "const_iterator_plain_call", "passed_back_plain_call", "passed_back_through_thunk",
             "distance", "free_function", "nontrivial_copy_through_thunk"]
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test count(n -> haskey(v, n), names) == length(names)
end
end # requires
