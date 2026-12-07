# =============================================================================
# A Julia vector where C++ takes or returns an array, live (2026-12-07)
#
# The rules of test_vectors.jl, on a library: vectors_test is built and
# wrapped, and called from Julia in a child, through the JIT and through
# thunks compiled ahead of time.
#
#   * a `std::vector` of plain data by value, by `const&` and by `&&` takes a
#     Julia vector: an empty one, a large one, one whose element type has to
#     be converted, vectors of vectors, of strings, of a library struct;
#   * one returned by value or by `const&` is a Julia vector, the C++ object
#     under `<name>_held` and the address under `<name>_ptr`;
#   * the types that only look like such an array are not: `std::vector<bool>`,
#     a library class named `vector` whose `data()` hands out no elements, a
#     vector of what is not plain data. The compiler says so;
#   * an out-parameter and a pointer are what they were.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const VCL_DIR = joinpath(@__DIR__, "vectors_test")
const VCL_PROBES = ["a_vector_by_reference", "a_vector_by_value", "records", "vectors_of_vectors", "strings", "enums",
                    "returned_by_value", "the_object_held", "returned_by_reference", "overloads", "not_arrays"]

# Regenerated each run: it holds absolute, machine-local paths.
function vcl_toml(aot::Bool)
    path = joinpath(VCL_DIR, "replibuild.toml")
    write(path, """
    [project]
    name = "vec"
    root = "$(escape_string(VCL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(VCL_DIR, "src", "vectors.cpp")))"]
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

function vcl_check_probe(r, names)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
end

if requires("vectors, live", :libJLCS, :clangxx)
@testset "A Julia vector where C++ takes or returns an array, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(VCL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = vcl_toml(false)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)
    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    own = meta["ownership"]
    # The signatures and the body of the method(s) of `name`.
    sigs(name) = String[String(m.captures[1]) for m in eachmatch(Regex("\nfunction " * name * "\\(([^\n]*)\\)(?:::[^\n]+)?\n"), code)]
    body(name) = (m = match(Regex("\nfunction " * name * "\\([^\n]*\n(.*?)\nend\n", "s"), code);
                  m === nothing ? "no function $name" : String(m.captures[1]))
    returns(name) = (m = match(Regex("\nfunction " * name * "\\([^\n]*\\)::([^\n]+)\n"), code);
                     m === nothing ? "" : String(m.captures[1]))
    vec(elem) = "vector<$elem, std::allocator<$elem> >"

    @testset "the compiler says which types are arrays, and of what" begin
        arrays = own["arrays"]
        described(k) = (a = arrays[k]; (a["depth"], a["strides"], a["leaf"]["size"], a["leaf"]["kind"], a["text"], a["plain"], a["builds"]))
        @test described(vec("int")) == (1, Any[], 4, 2, false, true, true)
        @test described(vec("double")) == (1, Any[], 8, 4, false, true, true)
        @test described(vec("vec::Pt")) == (1, Any[], 16, 12, false, true, true)
        @test arrays[vec("vec::Pt")]["leaf"]["type"] == "vec::Pt"
        # Vectors of vectors, found by what they are (the DWARF's spacing of
        # the closing brackets is its own).
        nested(depth, leaf) = only(k for k in keys(arrays) if arrays[k]["depth"] == depth && arrays[k]["leaf"]["type"] == leaf)
        @test described(nested(2, "vec::Pt")) == (2, Any[sizeof(Ptr) * 3], 16, 12, false, true, true)
        @test described(nested(3, "int")) == (3, Any[sizeof(Ptr) * 3, sizeof(Ptr) * 3], 4, 2, false, true, true)
        strs = only(k for k in keys(arrays) if occursin("basic_string<char", k))
        @test (arrays[strs]["depth"], arrays[strs]["text"], arrays[strs]["leaf"]["kind"], arrays[strs]["builds"]) == (2, true, 13, true)
        @test described(vec("vec::Color"))[3:4] == (4, 8)
        @test described(vec("unsigned char"))[3:4] == (1, 3)
        @test described(vec("const vec::Pt *"))[3:4] == (sizeof(Ptr), 5)
        # Described, and not plain data: no Julia vector is its elements.
        @test described(vec("vec::Token"))[6:7] == (false, false)
        @test described(vec("long double"))[3:4] == (16, 4)
        for k in keys(arrays)
            a = arrays[k]
            @test a["version"] == RepliBuild.OwnershipUnit.ARRAY_VERSION
            @test startswith(a["make_symbol"], "replibuild_own_arrmake_") && startswith(a["data_symbol"], "replibuild_own_arrdata_")
            @test !a["view"] && a["size"] == 3 * sizeof(Ptr)
        end
        # Asked by its name, and refused by the compiler: `std::vector<bool>`
        # has no `data()`, and the library's own `vector` hands out no elements.
        refused = Dict(String(n["key"]) => String(n["reason"]) for n in own["not_arrays"])
        @test sort!(collect(keys(refused))) == sort([vec("bool"), "vector<int>"])
        @test all(r -> r == RepliBuild.OwnershipUnit.NOT_AN_ARRAY, values(refused))
        @test !haskey(arrays, vec("bool")) && !haskey(arrays, "vector<int>")
        # Returned by value, `std::vector<bool>` is still held and ended.
        @test haskey(own["types"], vec("bool"))
        # Not asked at all: no vector.
        @test !any(k -> occursin("deque", k), vcat(collect(keys(arrays)), collect(keys(refused))))
        # The functions are in the library, and are not part of what it offers.
        syms = Set(String(get(f, "mangled", "")) for f in meta["functions"])
        @test !any(s -> startswith(s, "replibuild_own_"), syms)
        # The unit includes the library's header and the standard containers'
        # own, and nothing of its own but <cstddef>: no type of a header it
        # brought reaches the wrapper.
        unit = read(joinpath(VCL_DIR, ".replibuild_cache", "replibuild_own.cpp"), String)
        @test occursin(RepliBuild.OwnershipUnit.ARRAY_PREAMBLE, unit)
        @test !occursin("#include <memory>", unit)
        @test !occursin("_Lock_policy", code)
    end

    @testset "the wrapper: a vector where an array is taken" begin
        for f in ("vec_sum", "vec_sum_value", "vec_sum_moved", "vec_mean", "vec_twice_area", "vec_count_points",
                  "vec_sum_deep", "vec_count_color", "vec_sum_bytes", "vec_count_null")
            @test sigs(f) == [f == "vec_count_color" ? "cs::Any, c::Any" : sigs(f)[1]] && occursin("::Any", sigs(f)[1])
            @test occursin("RepliBuild.CxxArrays.array_arg(", body(f))
            # Built before the call, ended after it, whether it returns or throws.
            @test occursin(r"\(try GC\.@preserve _rb_a1 .* finally RepliBuild\.CxxObjects\.settle!\(_rb_a1\) end\)", body(f))
        end
        @test occursin("array_arg(Vector{Int32}, NTuple{24, UInt8}, _RB_ARR_", body("vec_sum"))
        @test occursin(", false, v)", body("vec_sum")) && occursin(", true, v)", body("vec_sum_value"))
        @test occursin("array_arg(Vector{Pt}, ", body("vec_twice_area"))
        @test occursin("array_arg(Vector{Vector{Pt}}, ", body("vec_count_points"))
        @test occursin("array_arg(Vector{Vector{Vector{Int32}}}, ", body("vec_sum_deep"))
        @test occursin("array_arg(Vector{String}, ", body("vec_total_chars"))
        @test occursin("_rb_a1 = ", body("vec_both")) && occursin("_rb_a3 = ", body("vec_both"))
        # A function C++ declares noexcept takes one the same way: one body.
        @test occursin("JITManager.invoke(", body("vec_mean"))
        # An out-parameter is what it was.
        @test !occursin("array_arg", body("vec_append"))
        # Told apart by what the vector holds, where an overload set disagrees.
        @test sort!([first(split(s, ",")) for s in sigs("vec_kind_of")]) ==
              ["v::Union{AbstractVector{Cdouble}", "v::Union{AbstractVector{Int32}"]
        @test sort!([first(split(s, ",")) for s in sigs("vec_scale")]) ==
              ["v::Union{AbstractVector{Int32}", "v::Union{AbstractVector{Int64}"]
        # A pointer beside an array of the same elements: the vector is the
        # pointer's, as it was, and the array takes none.
        @test sort!(sigs("vec_pick")) == ["p::Union{Ptr{Cint}, Ref{Cint}, AbstractVector{Cint}}", "v::Any"]
        @test count(m -> occursin("array_arg", m.match), eachmatch(r"\nfunction vec_pick\([^\n]*\n.*?\nend\n"s, code)) == 0
        # What is no array keeps its body.
        for f in ("vec_count_true", "vec_count_tokens", "vec_sum_long", "vec_block_size", "vec_deque_size")
            @test !occursin("array_arg", body(f))
        end
    end

    @testset "the wrapper: a vector where an array is returned" begin
        @test returns("vec_iota") == "Vector{Int32}"
        @test returns("vec_square") == "Vector{Pt}"
        @test returns("vec_grid") == "Vector{Vector{Pt}}"
        @test returns("vec_halves") == "Vector{Cdouble}"
        @test occursin("RepliBuild.CxxArrays.take!(Vector{Int32}, _RB_ARR_", body("vec_iota"))
        @test occursin("RepliBuild.CxxObjects.slot(NTuple{24, UInt8}, _RB_OWN_", body("vec_iota"))
        # The object itself, as the function returned it before.
        for f in ("vec_iota", "vec_square", "vec_grid", "vec_halves", "vec_colors", "vec_bytes")
            @test occursin("return RepliBuild.CxxObjects.born!(_rb_ret)", body(f * "_held"))
            @test occursin(Regex("\\b$(f)_held\\b"), code[first(findfirst("\nexport ", code)):end])
        end
        # By const reference: the vector, and the address under `_ptr`.
        for f in ("vec_Poly_points", "vec_Poly_points_quiet")
            @test returns(f) == "Vector{Pt}"
            @test occursin("return RepliBuild.CxxArrays.read(Vector{Pt}, _RB_ARR_", body(f))
            @test occursin("\nfunction $(f)_ptr(", code) && !occursin("CxxArrays", body(f * "_ptr"))
        end
        # A reference that is not const, and a pointer, keep the address.
        for f in ("vec_Poly_points_writable", "vec_Poly_points_address")
            @test returns(f) == "" && !occursin("CxxArrays", body(f))
        end
        # What is no array is the object, as before, with no sibling.
        for f in ("vec_bits", "vec_tokens")
            @test occursin("return RepliBuild.CxxObjects.born!(_rb_ret)", body(f))
            @test !occursin("\nfunction $(f)_held(", code)
        end
        # A constant per array type the text names, and the kind it is made of.
        ids = sort!(unique(String[m.captures[1] for m in eachmatch(r"\b_RB_ARR_(\d+)\b", code)]))
        @test length(ids) == 10
        for id in ids
            @test occursin("\nconst _RB_ARR_$id = RepliBuild.CxxArrays.Shape(_RB_OWN_$id, ", code)
            @test occursin("\nconst _RB_OWN_$id = RepliBuild.CxxObjects.Kind(", code)
        end
    end

    @testset "called from Julia, through the JIT" begin
        vcl_check_probe(run_isolated(`$(joinpath(VCL_DIR, "probe_vectors.jl")) $wrapper jit`; timeout = 900), VCL_PROBES)
    end

    @testset "called from Julia, through thunks compiled ahead of time" begin
        aot_wrapper = RepliBuild.wrap(vcl_toml(true))
        @test isfile(aot_wrapper)
        @test occursin("invoke_aot_ptr", read(aot_wrapper, String))
        vcl_check_probe(run_isolated(`$(joinpath(VCL_DIR, "probe_vectors.jl")) $aot_wrapper aot`; timeout = 900),
                        vcat(["aot_thunks_resolved"], VCL_PROBES))
    end
end
end # requires
