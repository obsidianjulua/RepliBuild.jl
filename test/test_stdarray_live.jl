# =============================================================================
# A Julia tuple where C++ takes a std::array, live (2026-12-08)
#
# The rules of test_stdarray.jl, on a library: stdarray_test is built and
# wrapped, and called from Julia in a child, through the JIT and through
# thunks compiled ahead of time.
#
#   * the build's compiler says which types are N elements of one type in the
#     object itself: `std::array` of a scalar, an enum, a struct, `bool`, and
#     of `std::array`; not the library's own class named `array` that holds
#     one more than it counts;
#   * a `std::vector` of them takes and returns a Julia vector of tuples, at
#     one and two levels, an out-parameter included (earcut's polygon);
#   * a `std::array` by value, by `const&` and by `&&` takes a tuple or a
#     `Ref` of one, by a reference the function writes a `Ref` of exactly its
#     tuple type; two overloads a tuple of two reaches take their own exact
#     tuples;
#   * one returned is its tuple, by value and by `const&`, and what it
#     returned before is `<name>_struct` and `<name>_ptr`;
#   * metadata without the compiler's answer wraps as it did;
#   * the C++ guard: neutered, the lookalike would be called a fixed array.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const SAL_DIR = joinpath(@__DIR__, "stdarray_test")
const SAL_PROBES = ["a_vector_of_arrays", "a_polygon", "returned_vectors", "out_parameters", "nested", "element_kinds",
                    "an_array_taken", "an_array_written", "overloads", "returned_arrays", "not_a_fixed_array"]

# Regenerated each run: it holds absolute, machine-local paths.
function sal_toml(aot::Bool)
    path = joinpath(SAL_DIR, "replibuild.toml")
    write(path, """
    [project]
    name = "sa"
    root = "$(escape_string(SAL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC"]
    source_files = ["$(escape_string(joinpath(SAL_DIR, "src", "stdarray.cpp")))"]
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

function sal_check_probe(r, names)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
end

if requires("stdarray, live", :libJLCS, :clangxx)
@testset "A Julia tuple where C++ takes a std::array, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(SAL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = sal_toml(false)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    own = meta["ownership"]
    sigs(name) = sort!(String[String(m.captures[1]) for m in eachmatch(Regex("\nfunction " * name * "\\(([^\n]*)\\)(?:::[^\n]+)?\n"), code)])
    body(name) = (m = match(Regex("\nfunction " * name * "\\([^\n]*\n(.*?)\nend\n", "s"), code);
                  m === nothing ? "no function $name" : String(m.captures[1]))

    @testset "the compiler says which types are fixed arrays, and of what" begin
        f = own["fixed_arrays"]
        described(k) = (f[k]["counts"], f[k]["elem"]["size"], f[k]["elem"]["kind"], f[k]["size"])
        @test described("array<double, 2UL>") == ([2], 8, 4, 16)
        @test described("array<int, 4UL>") == ([4], 4, 2, 16)
        @test described("array<std::array<double, 3UL>, 3UL>") == ([3, 3], 8, 4, 72)
        @test described("array<bool, 4UL>") == ([4], 1, 1, 4)
        @test described("array<unsigned char, 4UL>") == ([4], 1, 3, 4)
        @test described("array<sa::Color, 3UL>") == ([3], 1, 9, 3)
        @test described("array<sa::Pt, 2UL>")[1:3] == ([2], 16, 12) && f["array<sa::Pt, 2UL>"]["elem"]["type"] == "sa::Pt"
        @test all(k -> f[k]["version"] == RepliBuild.OwnershipUnit.FIXED_VERSION, keys(f))
        # Asked for their facts alone: none is a type held and ended.
        @test isempty(intersect(keys(f), keys(own["types"])))
        # A vector's leaf: a fixed array, two levels deep too...
        arrays = own["arrays"]
        leaf_fixed(pred) = [arrays[k]["leaf"]["fixed"] for k in keys(arrays) if pred(k)]
        @test all(x -> x isa AbstractDict, leaf_fixed(k -> occursin("std::array", k)))
        @test count(k -> occursin("std::array", k), keys(arrays)) == 6
        # ...and the library's own `array`, named like one, is none: the compiler says so.
        look = only(k for k in keys(arrays) if occursin("sa::array", k))
        @test arrays[look]["leaf"]["fixed"] === false
        @test !haskey(own, "not_fixed_arrays")
        # The unit states them; a C++ unit with no `std::array` would have no
        # such block (test_stdarray.jl).
        unit = read(joinpath(SAL_DIR, ".replibuild_cache", "replibuild_own.cpp"), String)
        @test occursin(RepliBuild.OwnershipUnit.FIXED_PREAMBLE, unit)
        @test occursin("\nRB_OWN_FIXED_ROW(", unit) && occursin("\nRB_OWN_ARRAY_FIXED_ROW(", unit)
        # Nothing it compiled is part of what the library offers.
        @test !any(fn -> startswith(String(get(fn, "mangled", "")), "replibuild_own_"), meta["functions"])
    end

    @testset "the wrapper" begin
        @test sigs("sa_sum2") == ["a::Union{NTuple{2, Any}, Base.RefValue{<:NTuple{2, Any}}, array_double_2UL}"]
        @test sigs("sa_isum4") == ["a::Union{NTuple{4, Any}, Base.RefValue{<:NTuple{4, Any}}, Ref{array_int_4UL}}"]
        @test occursin("RepliBuild.CxxArrays.fixed_out(NTuple{4, Int32}, ", body("sa_fill4"))
        @test length(sigs("sa_pick")) == 2 && all(s -> !occursin("Any}", s), sigs("sa_pick"))
        @test occursin("array_arg(Vector{Vector{NTuple{2, Cdouble}}}, ", body("sa_rings_sum"))
        @test occursin("array_arg(Vector{NTuple{3, NTuple{3, Cdouble}}}, ", body("sa_vtrace"))
        @test occursin("array_arg(Vector{NTuple{2, Pt}}, ", body("sa_vpts"))
        @test occursin("array_arg(Vector{array_double_2U}, ", body("sa_lookalike"))
        @test occursin("\nfunction sa_grid(n::Integer)::Vector{Vector{NTuple{2, Cdouble}}}\n", code)
        @test occursin("\nfunction sa_kept()::Vector{NTuple{2, Cdouble}}\n", code)
        # Returned, it is its tuple; what it returned before is a sibling.
        @test occursin("\nfunction sa_origin()::NTuple{2, Cdouble}\n", code)
        @test occursin("\nfunction sa_basis(i::Integer)::NTuple{3, Cdouble}\n", code)
        @test occursin("\nfunction sa_identity3()::NTuple{3, NTuple{3, Cdouble}}\n", code)
        @test occursin(", array_double_2UL)", body("sa_origin_struct"))
        @test occursin("Ptr{array_double_3UL}", body("sa_basis_ptr"))
        @test occursin("\nBase.convert(::Type{NTuple{2, Cdouble}}, x::array_double_2UL) = ", code)
    end

    @testset "metadata without the compiler's answer wraps as it did" begin
        old = deepcopy(meta)
        delete!(old["ownership"], "fixed_arrays")
        for a in values(old["ownership"]["arrays"])
            delete!(a["leaf"], "fixed")
        end
        cfg = RepliBuild.ConfigurationManager.load_config(toml_path)
        lib = joinpath(dirname(wrapper), "libsa.$(Base.Libc.Libdl.dlext)")
        res = redirect_stdout(devnull) do
            RepliBuild.Wrapper.generate_introspective_module_cpp(cfg, lib, old, "Sa", RepliBuild.Wrapper.create_type_registry(cfg), true)
        end
        text = res isa Tuple ? String(first(res)) : String(res)
        @test !occursin("fixed_value", text) && !occursin("fixed_arg", text) && !occursin("fixed_out", text)
        @test !occursin("NTuple{2, Any}", text) && !occursin("Base.convert(::Type{NTuple", text)
        @test occursin("\nfunction sa_sum2(a::array_double_2UL)\n", text)
        @test occursin("\nfunction sa_origin()\n", text) && !occursin("_struct(", text) && !occursin("sa_basis_ptr", text)
        # Every vector of a std::array refused as before, the lookalike's too.
        @test !occursin("Vector{NTuple", text) && !occursin("Vector{array_double_2U}", text)
    end

    @testset "the C++ guard: elements in the object, and nothing else" begin
        dir = mktempdir()
        src = joinpath(dir, "guard.cpp")
        guard(block) = (write(src, """
            #include <array>
            #include <type_traits>
            #include <vector>
            $(block)
            struct Look { double e[2]; double extra; constexpr const double* data() const { return e; }
                          constexpr std::size_t size() const { return 2; } };
            struct Far { const double* p = nullptr; const double* q = nullptr;
                         constexpr const double* data() const { return p; }
                         constexpr std::size_t size() const { return 2; } };
            static_assert(replibuild_force::fixed_is<std::array<double, 2>>::value, "array");
            static_assert(replibuild_force::fixed_is<std::array<std::array<double, 3>, 3>>::value, "nested");
            static_assert(!replibuild_force::fixed_is<Look>::value, "one more than it counts");
            static_assert(!replibuild_force::fixed_is<Far>::value, "elsewhere");
            static_assert(!replibuild_force::fixed_is<std::vector<int>>::value, "vector");
            static_assert(!replibuild_force::fixed_is<std::array<int, 0>>::value, "empty");
            """);
            success(pipeline(`clang++ -std=c++17 -fsyntax-only $src`; stdout = devnull, stderr = devnull)))
        @test guard(RepliBuild.OwnershipUnit.FIXED_PREAMBLE)
        # Neutered: with the size unasked, the class that holds one more is called one.
        neutered = replace(RepliBuild.OwnershipUnit.FIXED_PREAMBLE, "sizeof(T) == N * sizeof(E) && " => "")
        @test neutered != RepliBuild.OwnershipUnit.FIXED_PREAMBLE
        @test !guard(neutered)
        # ...and with the address unasked, a class whose elements are elsewhere.
        neutered2 = replace(RepliBuild.OwnershipUnit.FIXED_PREAMBLE,
                            "static_cast<const void*>(static_cast<const T&>(t).data()) == static_cast<const void*>(&t)" => "true")
        @test neutered2 != RepliBuild.OwnershipUnit.FIXED_PREAMBLE
        @test !guard(neutered2)
    end

    @testset "called from Julia, through the JIT" begin
        sal_check_probe(run_isolated(`$(joinpath(SAL_DIR, "probe_stdarray.jl")) $wrapper jit`; timeout = 900), SAL_PROBES)
    end

    @testset "called from Julia, through thunks compiled ahead of time" begin
        aot_wrapper = RepliBuild.wrap(sal_toml(true))
        @test isfile(aot_wrapper)
        @test occursin("invoke_aot_ptr", read(aot_wrapper, String))
        sal_check_probe(run_isolated(`$(joinpath(SAL_DIR, "probe_stdarray.jl")) $aot_wrapper aot`; timeout = 900),
                        vcat(["aot_thunks_resolved"], SAL_PROBES))
    end
end
end # requires
