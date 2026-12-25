# =============================================================================
# Functions the recipe names, live (2026-12-02)
#
# test_instantiate.jl (unit) checks the key, how an entry is read and the
# unit's text. This builds test/instantiate_test (a header of function
# templates, a member function template, a static member template and inline
# functions the library's own source never calls), with
# `-fvisibility=hidden`, three ways: not listed (none of them in the
# library, as before), listed (each one exported, wrapped and called through
# the wrapper in a child), and with entries the build cannot emit (one build
# error naming each, the good entries not blamed).
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const INSTANTIATE_DIR = joinpath(@__DIR__, "instantiate_test")

# What the fixture's recipe names, and the symbol each one is.
const INSTANTIATE_ENTRIES = [
    "inst::twice<double>(double)"            => "_ZN4inst5twiceIdEET_S1_",
    "inst::twice<int>(int, int)"             => "_ZN4inst5twiceIiEET_S1_S1_",
    "inst::scale<float>"                     => "_ZN4inst5scaleIfEET_S1_i",
    "inst::zero<double>"                     => "_ZN4inst4zeroIdEET_v",
    "inst::answer"                           => "_ZN4inst6answerEv",
    "inst::bump"                             => "_ZN4inst4bumpEi",
    "inst::Acc::apply<double (*)(double)>"   => "_ZNK4inst3Acc5applyIPFddEEEdT_d",
    "inst::Acc::clamp<int>"                  => "_ZN4inst3Acc5clampIiEET_S2_S2_S2_",
    "inst::Acc::get() const"                 => "_ZNK4inst3Acc3getEv",
    "inst::Grid<float, 4>::sum_as<double>"   => "_ZNK4inst4GridIfLi4EE6sum_asIdEET_v",
]

if requires("[types] instantiate, live", :libJLCS, :clangxx)
@testset "[types] instantiate, live" begin
    toml_path = joinpath(INSTANTIATE_DIR, "replibuild.toml")
    src = joinpath(INSTANTIATE_DIR, "src", "inst.cpp")
    inc = joinpath(INSTANTIATE_DIR, "include")
    md_path() = joinpath(built_output(toml_path), "compilation_metadata.json")
    lib_path() = joinpath(built_output(toml_path), "libinstantiate." * Base.Libc.Libdl.dlext)
    wrapper = joinpath(INSTANTIATE_DIR, "julia", "Instantiate.jl")
    unit = joinpath(INSTANTIATE_DIR, ".replibuild_cache", "replibuild_instantiate.cpp")
    sidecar = joinpath(INSTANTIATE_DIR, ".replibuild_cache", "replibuild_instantiate.json")
    symbols = last.(INSTANTIATE_ENTRIES)

    # Regenerated per build: it holds absolute, machine-local paths.
    function write_toml(entries::Vector{String}; headers::Vector{String} = ["inst/inst.hpp"])
        write(toml_path, """
        [project]
        name = "instantiate"
        # escape_string on every interpolated path: TOML basic strings take escapes.
        root = "$(escape_string(INSTANTIATE_DIR))"

        [compile]
        flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
        source_files = ["$(escape_string(src))"]
        include_dirs = ["$(escape_string(inc))"]
        visibility = "hidden"

        [link]
        enable_lto = false
        optimization_level = "2"

        [binary]
        type = "shared"

        [wrap]
        language = "cpp"

        [types]
        template_headers = [$(join(repr.(headers), ", "))]
        instantiate = [$(join(repr.(entries), ", "))]

        [cache]
        enabled = false
        """)
    end
    function build_logged()
        mktemp() do path, io
            redirect_stdout(io) do
                RepliBuild.build(toml_path)
            end
            close(io)
            read(path, String)
        end
    end
    exported() = RepliBuild.Compiler._runtime_defined_names(lib_path())
    mangled_of(md) = Set(String(f["mangled"]) for f in md["functions"])

    @testset "not listed: the library has none of the header's functions, as before" begin
        write_toml(String[])
        log = build_logged()
        @test !occursin("instantiate:", log)
        @test !isfile(unit) && !isfile(sidecar)
        dyn = exported()
        @test dyn !== nothing && "_ZN4inst7versionEv" in dyn
        @test dyn !== nothing && !any(in(dyn), symbols)
        @test !any(in(mangled_of(RepliBuild._read_json(md_path()))), symbols)
    end

    @testset "listed: each function emitted, exported under hidden visibility, wrapped and callable" begin
        write_toml(first.(INSTANTIATE_ENTRIES))
        log = build_logged()
        @test occursin("instantiate: $(length(symbols)) function(s) [types] instantiate names", log)
        @test isfile(unit)
        text = read(unit, String)
        @test occursin("#include \"inst/inst.hpp\"", text)
        @test occursin("RB_INSTANCE replibuild_instance_0 = replibuild_force::instance<double>::m(&inst::twice<double>);", text)
        @test occursin("RB_INSTANCE replibuild_instance_8 = replibuild_force::instance<>::mc(&inst::Acc::get);", text)
        @test sort(String.(RepliBuild._read_json(sidecar))) == sort(symbols)
        # The definitions are inline and hidden like any under
        # -fvisibility=hidden; the build makes them exportable.
        dyn = exported()
        @test dyn !== nothing
        if dyn !== nothing
            for s in symbols
                @test (s, s in dyn) == (s, true)
            end
            @test "_ZN4inst7versionEv" in dyn
        end
        md = RepliBuild._read_json(md_path())
        have = mangled_of(md)
        for s in symbols
            @test (s, s in have) == (s, true)
        end
        # The unit's helpers are not API.
        @test !any(f -> occursin("replibuild_force", String(get(f, "demangled", ""))) ||
                        occursin("replibuild_instance", String(get(f, "mangled", ""))), md["functions"])
        RepliBuild.wrap(toml_path)
        r = run_isolated(`$(joinpath(INSTANTIATE_DIR, "probe_instantiate.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["library_function", "overloaded_template_by_parameters", "template_one_overload",
                 "inline_free_functions", "static_member_template", "const_member_by_parameters",
                 "member_function_template", "member_template_of_class_template"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
    end

    # Under libstdc++ `std::string` is `std::__cxx11::basic_string`, and the
    # constant the unit holds such a function in is named with that tag
    # (`replibuild_instance_0B5cxx11`). Read without it, each of these entries
    # was refused as "a virtual member function" and the build stopped: every
    # entry of a library whose API is text. Stated by name, not by symbol: the
    # mangled names are the C++ runtime's.
    @testset "a function whose type names std::string is emitted, wrapped and callable" begin
        text_entries = ["inst::text_length", "inst::label<int>", "inst::Tag::text"]
        write_toml(vcat(first.(INSTANTIATE_ENTRIES), text_entries); headers = ["inst/inst.hpp", "inst/text.hpp"])
        log = build_logged()
        @test occursin("instantiate: $(length(symbols) + length(text_entries)) function(s) [types] instantiate names", log)
        md = RepliBuild._read_json(md_path())
        for n in ("inst::text_length(", "inst::label<int>(", "inst::Tag::text")
            @test (n, any(f -> occursin(n, String(get(f, "demangled", ""))), md["functions"])) == (n, true)
        end
        RepliBuild.wrap(toml_path)
        r = run_isolated(`$(joinpath(INSTANTIATE_DIR, "probe_text.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["string_parameter", "string_return_of_a_template", "string_return_of_a_member"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
    end

    # A function in namespace std was compiled into the library and dropped
    # by the standard-library screen, without a word: spdlog's
    # `std::make_shared<sink, A...>`, the only way to make the `sink_ptr` its
    # loggers take, and Boost.Multiprecision's `std::numeric_limits<number<…>>`
    # members (2026-12-12). An entry is the recipe's own line, so it is API
    # whatever namespace it is in; one the wrapper still cannot call is named.
    @testset "a function in namespace std the recipe names is API: wrapped and callable" begin
        std_entries = ["std::make_shared<inst::Widget, int>", "std::numeric_limits<inst::Q>::max",
                       "std::numeric_limits<inst::Q>::lowest", "inst::widget_value",
                       # A `long double` return no call carries: the wrapper's function is a refusal.
                       "std::numeric_limits<long double>::max"]
        write_toml(vcat(["inst::answer"], std_entries); headers = ["inst/inst.hpp", "inst/stdlib.hpp"])
        (logs, log) = Test.collect_test_logs() do
            build_logged()
        end
        @test occursin("instantiate: $(1 + length(std_entries)) function(s) [types] instantiate names", log)
        @test !any(l -> occursin("[types] instantiate", string(l.message)), logs)
        md = RepliBuild._read_json(md_path())
        demangled = [String(get(f, "demangled", "")) for f in md["functions"]]
        for n in ("std::make_shared<inst::Widget, int>(", "std::numeric_limits<inst::Q>::max()",
                  "std::numeric_limits<inst::Q>::lowest()", "std::numeric_limits<long double>::max()")
            @test (n, any(d -> occursin(n, d), demangled)) == (n, true)
        end
        # Only what the recipe names: the standard library's other functions
        # in the library (the control block's, the allocator's) stay out.
        @test count(d -> startswith(d, "std::") || occursin(" std::", first(split(d, '('))), demangled) == 4
        wlog = mktemp() do path, io
            redirect_stdout(io) do
                RepliBuild.wrap(toml_path)
            end
            close(io)
            read(path, String)
        end
        # Named by the existing rule, like any C++ function.
        code = read(wrapper, String)
        for f in ("std_make_shared_inst_Widget_int", "std_numeric_limits_inst_Q_max",
                  "std_numeric_limits_inst_Q_lowest", "inst_widget_value")
            @test (f, occursin("\nfunction $f(", code)) == (f, true)
        end
        # The one the wrapper cannot call is said, by entry; the rest are not.
        @test occursin("wrap: [types] instantiate: 1 entry is not called by the wrapper, its wrapper function " *
                       "is a refusal, whose message says why: `std::numeric_limits<long double>::max`", wlog)
        @test count("[types] instantiate:", wlog) == 1
        r = run_isolated(`$(joinpath(INSTANTIATE_DIR, "probe_stdlib.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["make_shared_owner_passed_by_value", "numeric_limits_specialization_members"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
    end

    @testset "an entry the build cannot emit is a build error that names it" begin
        write_toml(["inst::answer",                 # fine
                    "inst::twice<double>",          # two overloads
                    "inst::Acc::get()",             # the only get() is const
                    "inst::nosuch<int>",            # no such function
                    "inst::Shape::area",            # virtual
                    "inst::declared_only"])         # no body in the header
        err = try
            redirect_stdout(devnull) do
                RepliBuild.build(toml_path)
            end
            nothing
        catch e
            sprint(showerror, e)
        end
        @test err !== nothing
        if err !== nothing
            # The compiler's verdicts first, all of them in one error.
            @test occursin("[types] instantiate: 3 entries cannot be emitted", err)
            @test occursin("inst::twice<double>: names more than one overload: add the parameter list", err)
            @test occursin("inst::Acc::get(): no overload of `inst::Acc::get` takes exactly ()", err) &&
                  occursin("`const` after its parameter list", err)
            @test occursin("inst::nosuch<int>: does not compile:", err) && occursin("nosuch", err)
            @test !occursin("inst::answer:", err)                 # the good entry is not blamed
            @test occursin("inst/inst.hpp", err)                  # the headers it was tried against
        end
        # With those fixed, what only the IR shows.
        write_toml(["inst::answer", "inst::Shape::area", "inst::declared_only"])
        err = try
            redirect_stdout(devnull) do
                RepliBuild.build(toml_path)
            end
            nothing
        catch e
            sprint(showerror, e)
        end
        @test err !== nothing
        if err !== nothing
            @test occursin("[types] instantiate: 2 entries cannot be emitted", err)
            @test occursin("inst::Shape::area: is a virtual member function", err)
            @test occursin("inst::declared_only: has no body in the headers", err)
            @test !occursin("inst::answer:", err)
        end
    end
end
end # requires
