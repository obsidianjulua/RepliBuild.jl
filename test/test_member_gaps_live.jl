# =============================================================================
# Members with a ref-qualifier, constructor templates and hidden friends, live
# (2026-12-23)
#
# Three kinds of C++ function the build did not offer. A member declared `&` or
# `&&` is forced like any other inline member, with no recipe entry
# (simdjson's `parser::parse`), and `[types] instantiate` names a template's
# instance of one (toml++'s `for_each`). A constructor template's instance and
# a friend defined inside its class have no address to take, and an entry
# names them all the same. test/member_gaps_test has each, none of them used by
# the library's own source. Built with `-fvisibility=hidden`, wrapped, and
# called through the wrapper in a child; then the entries that name nothing.
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())
get!(ENV, "REPLIBUILD_JULIA_ENV", "none")

if requires("ref-qualified members, constructor templates, hidden friends, live", :libJLCS, :clangxx)
@testset "ref-qualified members, constructor templates, hidden friends, live" begin
    dir = joinpath(mktempdir(), "member_gaps_test")
    cp(joinpath(@__DIR__, "member_gaps_test"), dir)
    toml_path = joinpath(dir, "replibuild.toml")
    write_toml(entries) = write(toml_path, """
        [project]
        name = "membergaps"
        root = "$(escape_string(dir))"

        [compile]
        flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
        source_files = ["src/mg.cpp"]
        include_dirs = ["include"]
        visibility = "hidden"

        [link]
        enable_lto = false
        optimization_level = "2"

        [binary]
        type = "shared"

        [wrap]
        language = "cpp"

        [types]
        template_headers = ["mg/refq.hpp", "mg/byuse.hpp"]
        records = ["mg::Box", "mg::Day", "mg::Val<long>", "mg::Pair<int>"]
        instantiate = [$(join(repr.(entries), ", "))]

        [cache]
        enabled = false
        """)
    logged(f) = mktemp() do path, io
        r = redirect_stdout(f, io)
        close(io)
        (r, read(path, String))
    end
    refused(entries) = (write_toml(entries); try
        logged(() -> RepliBuild.build(toml_path))
        ""
    catch e
        sprint(showerror, e)
    end)

    entries = [
        "mg::Parser::for_each<std::function<void(int&)>>(std::function<void(int&)>&&) &",
        "mg::Parser::for_each<std::function<void(int)>>(std::function<void(int)>&&) const &",
        "mg::Box::Box(const int&)", "mg::Box::Box(int, int, int)", "mg::Box::Box(double*)",
        "mg::Val<long>::Val(const long&)",
        "mg::LongVal::Val(int&&)",                       # the class by an alias
        "mg::Val<long>::get() const",
        "mg::operator==(mg::Day, mg::Day)", "mg::operator<(const mg::Day&, const mg::Day&)",
        "mg::join(const mg::Day&, int)", "mg::join(double, int)",
        "mg::same::same(int)",                           # a function named as its namespace: no constructor
        "mg::operator==(const mg::Pair<int>&, const mg::Pair<int>&)",
        "mg::swap(mg::Pair<int>&, mg::Pair<int>&)",
    ]

    @testset "built, exported under hidden visibility, wrapped and callable" begin
        write_toml(entries)
        (lib, log) = logged(() -> RepliBuild.build(toml_path))
        @test occursin("instantiate: $(length(entries)) function(s) [types] instantiate names", log)
        md = RepliBuild._read_json(joinpath(dir, "julia", "compilation_metadata.json"))
        # The ref-qualified members are the forced unit's, with no entry.
        forced = Dict(String(r["symbol"]) => r for r in md["inline_methods"]["forced"])
        for (sym, ref) in ("_ZNR2mg6Parser4fillEi" => "&", "_ZNKR2mg6Parser4peekEv" => "&",
                           "_ZNO2mg6Parser5drainEv" => "&&", "_ZNO2mg6Parser4takeEv" => "&&")
            @test (sym, get(get(forced, sym, Dict()), "ref", nothing)) == (sym, ref)
            @test (sym, get(get(forced, sym, Dict()), "emitted", nothing)) == (sym, true)
        end
        # A member with none says nothing of one.
        @test haskey(forced, "_ZNK2mg6Parser5plainEi") && !haskey(forced["_ZNK2mg6Parser5plainEi"], "ref")
        dyn = RepliBuild.Compiler._runtime_defined_names(lib)
        syms = RepliBuild._read_json(joinpath(dir, ".replibuild_cache", "replibuild_instantiate_entries.json"))
        @test length(syms) == length(entries)
        for e in entries
            @test (e, !isempty(syms[e]) && all(in(dyn), syms[e])) == (e, true)
        end
        # The calls that found the friends and constructors are not API.
        @test !any(f -> occursin("replibuild_use", String(f["mangled"])), md["functions"])
        (wrapper, wlog) = logged(() -> RepliBuild.wrap(toml_path))
        @test !occursin("[types] instantiate:", wlog)          # every entry is called by the wrapper
        # The complete-object constructor of an instance, never its `C2`.
        @test occursin("_ZN2mg3BoxC1IiEERKT_", read(wrapper, String)) && !occursin("_ZN2mg3BoxC2I", read(wrapper, String))
        r = run_isolated(`$(joinpath(@__DIR__, "member_gaps_test", "probe.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["library_functions", "lvalue_member", "lvalue_kept_over_rvalue", "rvalue_only_member",
                 "default_argument_of_a_ref_qualified_member", "beside_a_template", "ref_qualified_template_instance",
                 "constructor_template_plain_data", "constructor_template_with_new", "hidden_friends",
                 "hidden_friends_of_a_class_template"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
    end

    @testset "an entry that names no such function is a build error saying why" begin
        # What the compiler says.
        err = refused(["mg::Box::Box<int>(const int&)", "mg::version", "mg::Box::Box", "mg::Box::Box(char)",
                       "mg::Box::Box(int, long)", "mg::nothere(const mg::Day&)", "mg::Parser::fill(int)",
                       "mg::operator<(mg::Day, int)"])
        @test occursin("C++ has no way to write a constructor's template arguments", err) &&
              occursin("`mg::Box::Box(const int&)`", err)
        @test occursin("mg::Box::Box: is a constructor, and an entry names a constructor template's instance by its parameter list", err)
        @test occursin("mg::Box::Box(char): is a constructor that is no template", err)
        @test occursin("mg::Box::Box(int, long): no constructor template of the class takes exactly (int, long)", err)
        @test occursin("mg::nothere(const mg::Day&): does not compile: no member named 'nothere' in namespace 'mg'", err)
        @test occursin("mg::Parser::fill(int): no overload of `mg::Parser::fill` takes exactly (int)", err) &&
              occursin("one declared with `&` or `&&` with that after it", err)
        @test occursin("mg::operator<(mg::Day, int): does not compile: no member named 'operator<' in namespace 'mg'", err)
        # What only the call shows.
        err = refused(["mg::gone(const mg::Day&)", "mg::join(const mg::Day&, long)"])
        @test occursin("mg::gone(const mg::Day&): is inlined into every caller (always_inline)", err)
        @test occursin("mg::join(const mg::Day&, long): no function of that name takes exactly (const mg::Day&, long)", err) &&
              occursin("reaches `mg::join(mg::Day const&, int)`", err)
    end
end
end # requires
