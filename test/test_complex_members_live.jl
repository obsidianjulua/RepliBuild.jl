# =============================================================================
# std::array members and Julia's complex numbers, live (2026-12-25)
#
# The rules of test_complex_members.jl on a library (complex_members_test),
# built, wrapped and called from Julia in a child:
#
#   * a `std::array` only a member names is asked about like one a function
#     names: its struct converts to its tuple and back, and `setmember!` takes
#     the tuple; `RepliBuild.member` still gives the struct;
#   * a Julia complex number goes where C++ takes a `std::complex`, alone and as
#     the element of a vector, a list, a view and any other container;
#   * what a function returns is the type it was;
#   * a library whose debug information has no layout of `std::complex` (it only
#     names one inside a `std::vector&`) takes a `Vector{ComplexF64}` too, and a
#     vector it returns stays the C++ object;
#   * metadata built before says nothing of such members and wraps as it did.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const CML_DIR = joinpath(@__DIR__, "complex_members_test")
const CML_PROBES = ["array_members_read", "array_members_written", "array_members_refused", "complex_members", "one_number",
                    "vectors", "views", "overloads"]

# Regenerated each run: it holds absolute, machine-local paths.
function cml_toml(dir, name, source, flags)
    path = joinpath(dir, "replibuild.toml")
    write(path, """
    [project]
    name = "$name"
    root = "$(escape_string(dir))"
    [compile]
    flags = $(repr(flags))
    source_files = ["$(escape_string(source))"]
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

function cml_check(r, names)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
end

if requires("std::array members and complex numbers, live", :libJLCS, :clangxx)
@testset "std::array members and Julia's complex numbers, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(CML_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = cml_toml(CML_DIR, "cm", joinpath(CML_DIR, "src", "cm.cpp"), ["-std=c++20", "-fPIC", "-fstandalone-debug"])
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    own = meta["ownership"]
    sigs(name) = sort!(String[String(m.captures[1]) for m in eachmatch(Regex("\nfunction " * name * "\\(([^\n]*)\\)(?:::[^\n]+)?\n"), code)])

    @testset "the compiler says which members are fixed arrays, and of what" begin
        t = own["members"]["types"]
        described(k) = (t[k]["how"], t[k]["counts"], t[k]["elem"]["size"], t[k]["elem"]["kind"], t[k]["size"])
        @test described("array<int, 3UL>") == ("fixed", [3], 4, 2, 12)
        @test described("array<cm::Pt, 2UL>") == ("fixed", [2], 16, 12, 32)
        @test described("array<std::array<short, 2UL>, 2UL>") == ("fixed", [2, 2], 2, 2, 8)
        # One a function names has its row there, and the member shares it.
        @test haskey(own["fixed_arrays"], "array<double, 2UL>") && !haskey(t, "array<double, 2UL>")
        @test collect(keys(own["fixed_arrays"])) == ["array<double, 2UL>"]
        why = Dict(s["key"] => s["reason"] for s in own["members"]["skipped"])
        # The library's own `array`, which holds one more than it counts.
        @test why["array<int, 5UL>"] == RepliBuild.OwnershipUnit.NOT_FIXED
        @test !haskey(own, "not_fixed_arrays")
        # A row of facts: nothing is compiled for it.
        unit = read(joinpath(CML_DIR, ".replibuild_cache", "replibuild_own.cpp"), String)
        @test occursin(r"\nRB_OWN_SEEN_ROW\((\d+), std::array<int, 3UL>\) RB_OWN_FIXED_FACTS\(\1, ", unit)
    end

    @testset "the wrapper" begin
        @test occursin("\nBase.convert(::Type{NTuple{3, Int32}}, x::array_int_3UL) = ", code)
        @test occursin("\nRepliBuild.CxxArrays.twin(::Type{array_int_3UL}) = NTuple{3, Int32}\n", code)
        @test occursin("\nRepliBuild.CxxArrays.twin(::Core.Type{complex_double}) = Base.ComplexF64\n", code)
        @test sigs("cm_abs_value") == ["z::Union{Base.Complex, complex_double}"]
        @test sigs("cm_abs_ref") == ["z::Union{Base.Complex, Base.RefValue{Base.ComplexF64}, Ref{complex_double}}"]
        # What a function returns did not move.
        @test occursin("\nfunction cm_ramp(n::Integer)::Vector{complex_double}\n", code)
        @test occursin("thunk\", complex_double, ", code)
    end

    @testset "metadata with no answer for a member wraps as it did" begin
        gen(md) = begin
            cfg = RepliBuild.ConfigurationManager.load_config(toml_path)
            res = redirect_stdout(devnull) do
                RepliBuild.Wrapper.generate_introspective_module_cpp(cfg, joinpath(dirname(wrapper), "libcm.$(Base.Libc.Libdl.dlext)"), md, "Cm",
                                                                     RepliBuild.Wrapper.create_type_registry(cfg), true)
            end
            String(res isa Tuple ? first(res) : res)
        end
        old = deepcopy(meta)
        filter!(kv -> get(last(kv), "how", "") != "fixed", old["ownership"]["members"]["types"])
        lines(t) = Set(l for l in split(t, '\n') if !startswith(l, "#") && !occursin("generated_at", l))
        moved = symdiff(lines(gen(deepcopy(meta))), lines(gen(old)))
        # The conversions, and the one member with no struct (`two`), written from bytes alone.
        @test !isempty(moved) && all(l -> occursin(r"^(?:Base\.convert|RepliBuild\.CxxArrays\.twin)\(.*\barray_", l) ||
                                          occursin(r"CxxMembers\.(?:Bytes|Field)\{.*# two$", l), moved)
    end

    @testset "called from Julia" begin
        cml_check(run_isolated(`$(joinpath(CML_DIR, "probe_complex_members.jl")) $wrapper`; timeout = 900), CML_PROBES)
    end

    @testset "a library that only names the element inside a vector" begin
        dir = mktempdir()
        src = joinpath(dir, "co.cpp")
        write(src, """
        #include <array>
        #include <complex>
        #include <vector>
        namespace co {
        struct Fr { std::array<int, 3> dims{1, 2, 3}; std::complex<double> z{1.0, 2.0}; };
        Fr* fr() { static Fr f; return &f; }
        double sum(const Fr* f) { return f->dims[0] + 10 * f->dims[1] + 100 * f->dims[2] + 1000 * f->z.real() + 10000 * f->z.imag(); }
        typedef std::vector<std::complex<double>> V;
        double im(const V& v) { double t = 0; for (auto& z : v) t += z.real() + 100 * z.imag(); return t; }
        void grow(V& v) { v.push_back({7.0, 8.0}); }
        V copy(const V& v) { return v; }
        }
        """)
        path = cml_toml(dir, "co", src, ["-std=c++17", "-fPIC"])
        redirect_stdout(devnull) do
            RepliBuild.build(path)
        end
        w = RepliBuild.wrap(path)
        text = read(w, String)
        @test !occursin("\nstruct complex_double\n", text)            # what makes it this case
        @test occursin("array_arg(Vector{Base.ComplexF64}, ", text)
        @test occursin("\nfunction co_copy(v)\n", text) || occursin(r"\nfunction co_copy\(v::[^\n]*\)\n", text)      # no return type: the object
        script = joinpath(dir, "probe.jl")
        write(script, """
        import RepliBuild
        Base.include(Main, ARGS[1])
        v = [1.0 + 2.0im]
        Co.co_grow(v)
        println("PROBE taken: ", Co.co_im([1.0 + 2.0im, 3]) == 204.0 ? "PASS" : "FAIL")
        println("PROBE written: ", v == [1.0 + 2.0im, 7.0 + 8.0im] ? "PASS" : "FAIL")
        o = Co.co_copy(v)
        println("PROBE returned: ", o isa RepliBuild.CxxObjects.Owned && Co.co_im(o) == 1008.0 ? "PASS" : "FAIL \$(typeof(o))")
        println("PROBE elements: ", collect(RepliBuild.elements(o)) == v ? "PASS" : "FAIL")
        # Members the wrapper has no struct for: bytes to read, as they were, and written from what they are.
        f = Co.co_fr()
        b = RepliBuild.member(f, :dims)
        RepliBuild.setmember!(f, :dims, (4, 5, 6)); RepliBuild.setmember!(f, :z, 7 + 8im)
        said = Co.co_sum(f)
        RepliBuild.setmember!(f, :dims, b)
        println("PROBE members: ", (b isa NTuple{12,UInt8} && reinterpret(NTuple{3,Cint}, b) == (1, 2, 3) && said == 87654.0 &&
                                    Co.co_sum(f) == 87321.0) ? "PASS" : "FAIL \$b \$said")
        println("PROBE_DONE")
        """)
        cml_check(run_isolated(`$script $w`; timeout = 900), ["taken", "written", "returned", "elements", "members"])
    end
end
end # requires
