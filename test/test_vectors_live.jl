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
#   * a `std::vector<T>&` the function writes takes a Julia `Vector`, which
#     is overwritten with what the function left once the call has returned:
#     longer, shorter, empty; nothing when the call throws; vectors of vectors
#     and of strings; one vector at two such positions refused;
#   * a pointer to a vector is what it was.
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
                    "returned_by_value", "the_object_held", "an_out_parameter", "out_parameters_of_vectors_and_strings",
                    "an_out_parameter_and_a_return", "an_out_parameter_and_a_throw", "two_out_parameters", "out_parameter_objects",
                    "out_parameter_overloads", "returned_by_reference", "overloads", "not_arrays"]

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
    # Whether a refused write-back left the returned object allocated is
    # measured where the C library says what is allocated (glibc).
    glibc = Sys.islinux() && Base.BinaryPlatforms.libc(Base.BinaryPlatforms.HostPlatform()) == "glibc"
    @test !glibc || !occursin("allocation not measured", r.output)
    glibc || @info "test_vectors_live: this host's C library does not report allocations; the returned object's end after a refused write-back was not measured"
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
        # Named by the library at one out-parameter and nowhere else.
        @test described(vec("unsigned short")) == (1, Any[], 2, 3, false, true, true)
        @test described(vec("const vec::Pt *"))[3:4] == (sizeof(Ptr), 5)
        # Not plain data: asked again as a container, whose elements are held
        # copies (test_containers_live.jl), and no array.
        @test !haskey(arrays, vec("vec::Token")) && own["containers"][vec("vec::Token")]["form"] == "range"
        @test own["containers"][vec("vec::Token")]["parts"][1]["type"] == "vec::Token"
        @test described(vec("long double"))[3:4] == (16, 4)
        for k in keys(arrays)
            a = arrays[k]
            @test a["version"] == RepliBuild.OwnershipUnit.ARRAY_VERSION
            @test startswith(a["make_symbol"], "replibuild_own_arrmake_") && startswith(a["data_symbol"], "replibuild_own_arrdata_")
            @test !a["view"] && a["size"] == 3 * sizeof(Ptr)
        end
        # Asked by its name, and refused by the compiler: the library's own `vector`
        # hands out no elements. (`std::vector<bool>` has no `data()` either, and is a
        # container of values: test_value_elements_live.jl.)
        refused = Dict(String(n["key"]) => String(n["reason"]) for n in own["not_arrays"])
        @test sort!(collect(keys(refused))) == ["vector<int>"]
        @test all(r -> r == RepliBuild.OwnershipUnit.NOT_AN_ARRAY, values(refused))
        @test !haskey(arrays, vec("bool")) && !haskey(arrays, "vector<int>")
        @test own["containers"][vec("bool")]["version"] == RepliBuild.OwnershipUnit.VALUES_VERSION
        # Returned by value, `std::vector<bool>` can still be held and ended.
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
        # Told apart by what the vector holds, where an overload set disagrees.
        # (`arg…`: the refusals of what says nothing of which vector it is.)
        takes(f) = sort!([first(split(s, ",")) for s in sigs(f) if !startswith(s, "arg1::")])
        @test takes("vec_kind_of") ==
              ["v::Union{AbstractVector{Cdouble}", "v::Union{AbstractVector{Int32}"]
        @test takes("vec_scale") ==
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

    @testset "the wrapper: a vector the function writes" begin
        for f in ("vec_append", "vec_refill", "vec_clear", "vec_reverse", "vec_upper", "vec_refill_checked", "vec_drain")
            b = body(f)
            @test (f, occursin("_rb_o1 = RepliBuild.CxxArrays.array_inout(", b)) == (f, true)
            # Written back around the call, so only when it returned; what
            # was built is ended whether it returned or threw.
            @test (f, occursin(r"\(try RepliBuild\.CxxArrays\.written!\(_rb_o1, GC\.@preserve _rb_o1 .* finally RepliBuild\.CxxArrays\.settle!\(_rb_o1\) end\)", b)) == (f, true)
            @test (f, occursin("array_arg", b)) == (f, false)
        end
        @test occursin("array_inout(Vector{Int32}, NTuple{24, UInt8}, _RB_ARR_", body("vec_append"))
        @test occursin("array_inout(Vector{Pt}, ", body("vec_reverse"))
        @test occursin("array_inout(Vector{String}, ", body("vec_upper"))
        # A vector type the library names only where it writes one.
        @test occursin("array_inout(Vector{UInt16}, ", body("vec_squares"))
        # One read and one written in one call.
        @test occursin("array_arg(Vector{Pt}, ", body("vec_split")) && occursin("array_inout(Vector{Vector{Pt}}, ", body("vec_split"))
        @test occursin("array_arg(Vector{Int32}, ", body("vec_mirror")) && occursin("_rb_o2 = RepliBuild.CxxArrays.array_inout(", body("vec_mirror"))
        @test !occursin("distinct_outputs", body("vec_mirror"))
        # Two written: one vector at both is refused before anything is built.
        b = body("vec_exchange")
        @test occursin("RepliBuild.CxxArrays.distinct_outputs(a, b)\n", b)
        @test findfirst("distinct_outputs", b)[1] < findfirst("array_inout", b)[1]
        @test occursin("written!(_rb_o2, RepliBuild.CxxArrays.written!(_rb_o1, ", b)
        # One that reads and one that writes under one name: the one that
        # writes is wrapped, and it is the only method.
        @test sigs("vec_tally") == ["v::Any"]
        @test occursin("array_inout", body("vec_tally")) && occursin("_ZN3vec5tallyERSt6vectorIiSaIiEE_thunk", body("vec_tally"))
        @test !occursin("_ZN3vec5tallyERKSt6vectorIiSaIiEE", code)
        # A pointer beside an array the function writes: the vector is the pointer's.
        @test sort!(sigs("vec_place")) == ["p::Union{Ptr{Cint}, Ref{Cint}, AbstractVector{Cint}}", "v::Any"]
        @test count(m -> occursin("array_inout", m.match), eachmatch(r"\nfunction vec_place\([^\n]*\n.*?\nend\n"s, code)) == 0
        # A reference to a class beside a vector, the same vector after it in
        # both: both take a Julia vector there.
        @test sort!(sigs("vec_route")) == ["p::Ref{Pt}, log::Any", "path::Any, log::Any"]
        @test count(m -> occursin(r"_rb_o2 = RepliBuild\.CxxArrays\.array_inout\(Vector\{Int32\}", m.match),
                    eachmatch(r"\nfunction vec_route\([^\n]*\n.*?\nend\n"s, code)) == 2
        # `std::vector<bool>&` is no array of `bool`s: a container's functions write it.
        @test !occursin("CxxArrays", body("vec_set_bits"))
        # One written and an object returned by value: the return is made a
        # Julia value inside the `try`, before the vector is written back, so
        # a write-back that raises leaves no C++ object unended.
        made(value) = Regex("return GC\\.@preserve _rb_ret \\(try RepliBuild\\.CxxArrays\\.written!\\(_rb_o1, GC\\.@preserve _rb_o1 " *
                            "\\(RepliBuild\\.JITManager\\.invoke[^\n]*; " * value * "[^\n]*\\)\\) finally RepliBuild\\.CxxArrays\\.settle!\\(_rb_o1\\) end\\)")
        @test returns("vec_take_evens") == "Vector{Int32}"
        @test occursin(made("RepliBuild\\.CxxArrays\\.take!\\(Vector\\{Int32\\}, _RB_ARR_\\d+, _rb_ret\\)"), body("vec_take_evens"))
        @test occursin(made("RepliBuild\\.CxxObjects\\.born!\\(_rb_ret\\)"), body("vec_take_evens_held"))
        # With nothing written the body is what it was: the call, then the return.
        @test occursin(r"GC\.@preserve _rb_ret RepliBuild\.JITManager\.invoke[^\n]*\n\s*return RepliBuild\.CxxArrays\.take!\(", body("vec_iota"))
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
        # Bits are no array, and come back by their values, with the object under `_held`.
        @test returns("vec_bits") == "Vector{Bool}" && !occursin("CxxArrays", body("vec_bits"))
        @test occursin("return RepliBuild.CxxObjects.born!(_rb_ret)", body("vec_bits_held"))
        # An enum's elements are the enum; a class's are held copies, and the
        # object is under `_held`.
        @test returns("vec_colors") == "Vector{Color}"
        @test returns("vec_tokens") == "Vector{RepliBuild.CxxObjects.Owned{Token}}"
        @test occursin("return RepliBuild.CxxObjects.born!(_rb_ret)", body("vec_tokens_held"))
        # A constant per array type the text names, and the kind it is made of.
        ids = sort!(unique(String[m.captures[1] for m in eachmatch(r"\b_RB_ARR_(\d+)\b", code)]))
        @test length(ids) == 11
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
