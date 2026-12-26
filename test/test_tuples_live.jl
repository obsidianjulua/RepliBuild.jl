# =============================================================================
# A Julia Pair or Tuple where C++ takes a std::pair or a std::tuple, live (2026-12-25)
#
# The rules of test_tuples.jl on a library (tuples_test), built, wrapped and called from
# Julia in a child:
#
#   * the compiler says what each element of a pair or a tuple of plain data is and where,
#     and what only looks like one (a library's own, one of references, one with a string)
#     is none;
#   * a Pair, a tuple and a Ref of either go where C++ takes one, by value and by every
#     reference; what a function writes is in the Ref after the call;
#   * what a function returns is the struct it was, which converts; `setmember!` takes them;
#   * a library whose debug information has no layout of the type takes them too, and the
#     block of C++ that asks brings nothing into its wrapper;
#   * metadata built before says nothing of them and wraps as it did.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const TPL_DIR = joinpath(@__DIR__, "tuples_test")
const TPL_PROBES = ["by_value", "by_reference", "written", "two_written", "elements", "refused", "returns", "members", "overloads", "methods", "inside_a_vector"]

# Regenerated each run: it holds absolute, machine-local paths.
function tpl_toml(dir, name, source, flags)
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

function tpl_check(r, names)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test sort!(collect(setdiff(keys(v), ("PROBE_DONE",)))) == sort(names)
end

if requires("std::pair and std::tuple, live", :libJLCS, :clangxx)
@testset "a Julia Pair or Tuple where C++ takes a std::pair or a std::tuple, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(TPL_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = tpl_toml(TPL_DIR, "tp", joinpath(TPL_DIR, "src", "tp.cpp"), ["-std=c++20", "-fPIC", "-fstandalone-debug"])
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    wrapper = RepliBuild.wrap(toml_path)
    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    own = meta["ownership"]
    sigs(name) = sort!(String[String(m.captures[1]) for m in eachmatch(Regex("\nfunction " * name * "\\(([^\n]*)\\)(?:::[^\n]+)?\n"), code)])

    @testset "the compiler says what each element is, and where" begin
        t = own["tuples"]
        elems(k) = [(e["offset"], e["size"], e["kind"]) for e in t[k]["elems"]]
        @test (t["pair<int, double>"]["form"], t["pair<int, double>"]["size"], elems("pair<int, double>")) == ("pair", 16, [(0, 4, 2), (8, 8, 4)])
        # The order C++ counts them in; where they lie is the standard library's.
        @test (t["tuple<int, double, char>"]["form"], [e[2:3] for e in elems("tuple<int, double, char>")]) == ("tuple", [(4, 2), (8, 4), (1, 13)])
        @test allunique(first.(elems("tuple<int, double, char>")))
        # One only a member has, and one only inside another.
        @test haskey(t, "pair<short, char>") && haskey(t, "pair<int, char>")
        why = Dict(n["key"] => n["reason"] for n in own["not_tuples"])
        @test sort!(collect(keys(why))) == ["pair<short, short>", only(k for k in keys(why) if occursin("basic_string", k)), "tuple<int &, int &>", "tuple<int, int>"]
        @test all(==(RepliBuild.OwnershipUnit.NOT_A_TUPLE), values(why))
        # A row of facts: nothing is compiled for it, and no other row is changed by it.
        unit = read(joinpath(TPL_DIR, ".replibuild_cache", "replibuild_own.cpp"), String)
        @test occursin(r"\nRB_OWN_TUPLE_ROW\(\d+, std::tuple<int, double, char>\)   // ", unit)
        @test occursin(r"\nRB_OWN_ROW\(\d+, [^\n]*tp::tup_make", unit) && own["types"]["tuple<int, double, char>"]["ends"] == false
        @test !any(s -> startswith(s["key"], "tuple ") || startswith(s["key"], "member "), own["skipped"])
        @test !any(f -> occursin("tup_", f["name"]) && occursin("replibuild_force", f["demangled"]), meta["functions"])
    end

    @testset "the wrapper" begin
        @test sigs("tp_pair_sum") == ["p::Union{Base.Pair, Core.Tuple{Any, Any}, pair_int_double}"]
        @test sigs("tp_tup_sum_ref") == ["t::Union{Core.Tuple{Any, Any, Any}, Base.RefValue{<:Core.Tuple{Any, Any, Any}}, Ref{tuple_int_double_char}}"]
        @test sigs("tp_near2") == ["arg0::Union{Base.Pair, pair_int_double}", "arg0::Union{Core.Tuple{Any, Any, Any}, tuple_int_double_int}", "arg0::tuple_int_double"]
        @test sigs("tp_look_pair") == ["p::Ref{pair_short_short}"] && sigs("tp_look_tuple") == ["t::tuple_int_int"]
        # What a function returns did not move.
        @test occursin(r"9pair_makeEid_thunk\", pair_int_double, ", code) && occursin(r"8tup_makeEidc_thunk\w*\", tuple_int_double_char, |_rb_ret = \S*return_slot\(tuple_int_double_char\)", code)
    end

    @testset "metadata with no answer wraps as it did" begin
        gen(md) = begin
            cfg = RepliBuild.ConfigurationManager.load_config(toml_path)
            res = redirect_stdout(devnull) do
                RepliBuild.Wrapper.generate_introspective_module_cpp(cfg, joinpath(dirname(wrapper), "libtp.$(Base.Libc.Libdl.dlext)"), md, "Tp",
                                                                     RepliBuild.Wrapper.create_type_registry(cfg), true)
            end
            String(res isa Tuple ? first(res) : res)
        end
        old = deepcopy(meta)
        delete!(old["ownership"], "tuples"); delete!(old["ownership"], "not_tuples")
        text = gen(old)
        @test !occursin("CxxTuples", text) && !occursin("Base.Pair", text) && !occursin("Core.Tuple", text)
        @test occursin("\nfunction tp_pair_sum(p::pair_int_double)", text) && occursin("\nfunction tp_tup_grow(t::Ref{tuple_int_double_char})", text)
        exports(t) = sort!([strip(n) for m in eachmatch(r"\nexport ([^\n]*)", t) for n in split(m.captures[1], ',')])
        @test exports(text) == exports(gen(deepcopy(meta)))
    end

    @testset "called from Julia" begin
        tpl_check(run_isolated(`$(joinpath(TPL_DIR, "probe_tuples.jl")) $wrapper`; timeout = 900), TPL_PROBES)
    end

    @testset "a library with no layout of the types, compiled as C++14" begin
        dir = mktempdir()
        src = joinpath(dir, "mi.cpp")
        write(src, """
        #include <tuple>
        #include <utility>
        namespace mi {
        struct Fr { std::pair<int, double> pr{1, 2.5}; std::tuple<short, long> tu{short(3), 4}; };
        Fr* fr() { static Fr f; return &f; }
        double sum(const Fr* f) { return f->pr.first + 10 * f->pr.second + 1000 * std::get<0>(f->tu) + 10000 * std::get<1>(f->tu); }
        int of(const std::pair<short, char>& p) { return p.first + 10 * p.second; }
        void flip(std::tuple<int, float>& t) { t = std::make_tuple(int(std::get<1>(t)), float(std::get<0>(t))); }
        }
        """)
        small = tpl_toml(dir, "mi", src, ["-std=c++14", "-fPIC"])
        redirect_stdout(() -> RepliBuild.build(small), devnull)
        w = RepliBuild.wrap(small)
        text = read(w, String)
        # The block that asks includes one header, and none of it reaches the wrapper.
        @test sort!([String(strip(n)) for m in eachmatch(r"\nexport ([^\n]*)", text) for n in split(m.captures[1], ',')]) ==
              sort!(["mi_fr", "mi_sum", "mi_of", "mi_flip", "Fr", "setproperties", "setproperty"])
        @test !occursin("\nstruct pair_", text) && occursin("CxxMembers.Packed{_RB_TUP_", text)
        probe = joinpath(dir, "probe.jl")
        write(probe, """
        import RepliBuild
        Base.include(Main, abspath(ARGS[1]))
        const RB = RepliBuild
        ok(name, x) = println("PROBE ", name, ": ", x === true ? "PASS" : "FAIL " * repr(x))
        f = Mi.mi_fr()
        ok("reads", Mi.mi_sum(f) == 1 + 25 + 3000 + 40000)
        RB.setmember!(f, :pr, 5 => 6.5); RB.setmember!(f, :tu, (7, 8))
        ok("members", Mi.mi_sum(f) == 5 + 65 + 7000 + 80000 || Mi.mi_sum(f))
        ok("reference", (Mi.mi_of(1 => 2), Mi.mi_of((3, 4))) == (21, 43))
        r = Ref((1, 2.0f0)); Mi.mi_flip(r)
        ok("written", r[] === (2, 1.0f0) || r[])
        println("PROBE_DONE")
        """)
        tpl_check(run_isolated(`$probe $w`; timeout = 600), ["reads", "members", "reference", "written"])
    end
end
end # requires
