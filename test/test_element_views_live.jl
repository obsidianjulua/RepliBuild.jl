# =============================================================================
# A Julia vector where C++ takes a view of elements, live (2026-12-23)
#
# The rules of test_element_views.jl, on a library: element_views_test is built and
# wrapped, and called from Julia in a child, through the JIT and through thunks
# compiled ahead of time.
#
#   * the build's compiler says which types are views: `std::span`, the library's own
#     `Slice`; not a class that owns its elements and has all the rest;
#   * the C++ gets the address of the caller's own vector, or of a converted copy; it
#     writes only into dense storage of exactly its elements;
#   * a view returned is a copy of what it is over, and what the function returned
#     before is `<name>_struct`;
#   * beside an overload that takes a vector already, a view takes none;
#   * metadata without the compiler's answer wraps as it did.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const EVL_DIR = joinpath(@__DIR__, "element_views_test")
const EVL_PROBES = ["read", "in_place", "element_types", "a_fixed_length", "written", "returned", "no_view", "overloads",
                    "compiled_and_collected"]

# Regenerated each run: it holds absolute, machine-local paths.
function evl_toml(aot::Bool)
    path = joinpath(EVL_DIR, "replibuild.toml")
    write(path, """
    [project]
    name = "ev"
    root = "$(escape_string(EVL_DIR))"

    [compile]
    flags = ["-std=c++20", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(EVL_DIR, "src", "views.cpp")))"]
    aot_thunks = $(aot)

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    return path
end

function evl_check_probe(r, names)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
end

if requires("views of elements, live", :libJLCS, :clangxx)
@testset "A Julia vector where C++ takes a view of elements, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(EVL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = evl_toml(false)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    own = meta["ownership"]
    any_n = "18446744073709551615UL"

    @testset "the compiler says which types are views, and of what" begin
        v = own["element_views"]
        described(k) = (v[k]["view"], v[k]["writes"], v[k]["leaf"]["kind"], v[k]["leaf"]["size"])
        @test described("span<const int, $any_n>") == (true, false, 2, 4)
        @test described("span<double, $any_n>") == (true, true, 4, 8)
        @test described("Slice<int>") == (true, true, 2, 4)
        @test described("Slice<const long>") == (true, false, 2, 8)
        @test described("Slice<char>") == (true, true, 13, 1)
        @test v["span<const ev::Pt, $any_n>"]["leaf"]["type"] == "ev::Pt"
        @test all(e -> e["version"] == RepliBuild.OwnershipUnit.ARRAY_VERSION && e["ends"] == false, values(v))
        # The class that owns its elements was asked about, and is none.
        @test [n["key"] for n in own["not_element_views"]] == ["Owner"]
        # Views of characters are the text path's, one with its elements inside nobody's.
        @test haskey(own["views"], "TextSlice")
        @test isempty(intersect(keys(v), ("TextSlice", "Inline4", "Owner")))
        # Nothing about one is held, ended, or an array that owns its elements.
        @test isempty(intersect(keys(v), keys(own["types"])))
        @test !any(k -> occursin("span", k) || occursin("Slice", k), keys(own["arrays"]))
        @test !any(f -> startswith(String(get(f, "mangled", "")), "replibuild_own_"), meta["functions"])
    end

    sigs(name) = sort!(String[String(m.captures[1]) for m in eachmatch(Regex("\nfunction " * name * "\\(([^\n]*)\\)(?:::[^\n]+)?\n"), code)])
    @testset "the wrapper" begin
        # A `noexcept` function takes the thunk too: one body makes a view.
        @test sigs("ev_sum") == ["v::Union{AbstractVector, span_const_int_$(any_n)}"]
        @test sigs("ev_sum_ref") == ["v::Union{AbstractVector, Ref{span_const_int_$(any_n)}}"]
        @test sigs("ev_by_element") == ["v::Union{AbstractVector{Cdouble}, span_const_double_$(any_n)}",
                                        "v::Union{AbstractVector{Int32}, span_const_int_$(any_n)}"]
        for f in ("ev_beside_vector", "ev_beside_pointer", "ev_beside_list")
            @test "arg0::span_const_int_$(any_n)" in sigs(f)
        end
        @test occursin("\nfunction ev_table()::Vector{Int32}\n", code) && occursin("\nfunction ev_table_struct()\n", code)
        @test occursin("\nfunction ev_evens()::Vector{Int32}\n", code) && occursin("not offered as `ev_evens_struct`", code)
        @test sigs("ev_owner_sum") == ["o::Any"] || !occursin("AbstractVector", only(sigs("ev_owner_sum")))
    end

    @testset "metadata without the compiler's answer wraps as it did" begin
        old = deepcopy(meta)
        delete!(old["ownership"], "element_views")
        delete!(old["ownership"], "not_element_views")
        cfg = RepliBuild.ConfigurationManager.load_config(toml_path)
        lib = joinpath(dirname(wrapper), "libev.$(Base.Libc.Libdl.dlext)")
        res = redirect_stdout(devnull) do
            RepliBuild.Wrapper.generate_introspective_module_cpp(cfg, lib, old, "Ev", RepliBuild.Wrapper.create_type_registry(cfg), true)
        end
        text = res isa Tuple ? String(first(res)) : String(res)
        @test !occursin("CxxViews", text) && !occursin("ev_table_struct", text)
        @test occursin("\nfunction ev_sum(v::span_const_int_$(any_n))\n", text)
        @test occursin("\nfunction ev_table()\n", text)
    end

    @testset "called from Julia, through the JIT" begin
        evl_check_probe(run_isolated(`$(joinpath(EVL_DIR, "probe_views.jl")) $wrapper jit`; timeout = 900), EVL_PROBES)
    end

    @testset "called from Julia, through thunks compiled ahead of time" begin
        aot_wrapper = RepliBuild.wrap(evl_toml(true))
        @test isfile(aot_wrapper)
        @test occursin("invoke_aot_ptr", read(aot_wrapper, String))
        evl_check_probe(run_isolated(`$(joinpath(EVL_DIR, "probe_views.jl")) $aot_wrapper aot`; timeout = 900),
                        vcat(["aot_thunks_resolved"], EVL_PROBES))
    end
end
end # requires
