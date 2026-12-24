# =============================================================================
# A class template's specialization with a member that does not compile, live
# (2026-12-23)
#
# `[types] templates` writes `template class T;`, which compiles every member of
# T, and one that is an error for those arguments (a `static_assert` on them)
# stopped the whole build: no `Eigen::Matrix<…>` could be listed. Such an entry
# is now compiled one member at a time by the forced unit; the members that do
# not compile are left out and named. test/partial_template_test has a
# constructor, a member function and a conversion of that kind, an element type
# from a header of its own, a specialization with nothing wrong (still
# instantiated whole), and `std::vector<std::unique_ptr<int>>`, whose copying
# members are errors. Built without `-fstandalone-debug`, on purpose: the
# templates unit has to describe a class none of whose constructors it compiles.
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())
get!(ENV, "REPLIBUILD_JULIA_ENV", "none")

if requires("[types] templates with a member that does not compile, live", :libJLCS, :clangxx)
@testset "[types] templates with a member that does not compile, live" begin
    dir = joinpath(mktempdir(), "partial_template_test")
    cp(joinpath(@__DIR__, "partial_template_test"), dir)
    toml_path = joinpath(dir, "replibuild.toml")
    write_toml(templates) = write(toml_path, """
        [project]
        name = "partialtemplates"
        root = "$(escape_string(dir))"

        [compile]
        flags = ["-std=c++17", "-fPIC", "-O2"]
        source_files = ["src/pt.cpp"]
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
        template_headers = ["pt/pt.hpp", "pt/elem.hpp", "<memory>"]
        templates = [$(join(repr.(templates), ", "))]

        [cache]
        enabled = false
        """)
    logged(f) = mktemp() do path, io
        r = redirect_stdout(f, io)
        close(io)
        (r, read(path, String))
    end
    unit() = read(joinpath(dir, ".replibuild_cache", "replibuild_templates.cpp"), String)

    @testset "each member that compiles is in the library, each that does not is named" begin
        write_toml(["pt::Vec<double, 2>", "pt::Num<double>", "pt::Result<double>", "pt::Vec<pt::Elem, 2>",
                    "pt::Whole<int>", "std::vector<std::unique_ptr<int>>"])
        (lib, log) = logged(() -> RepliBuild.build(toml_path))
        @test occursin("templates: pt::Vec<double, 2>, pt::Num<double>, pt::Result<double>, pt::Vec<pt::Elem, 2>, " *
                       "std::vector<std::unique_ptr<int>>: a member does not compile for these arguments", log)
        text = unit()
        @test occursin("\ntemplate class pt::Whole<int>;\n", text)
        @test occursin("\ntemplate void replibuild_force::whole<pt::Num<double>>(pt::Num<double>*);\n", text)
        @test count(startswith("template class "), eachline(IOBuffer(text))) == 1
        # The dropped ones, each with the compiler's message, and no other.
        dropped = split(match(r"templates: \d+ member\(s\) of \[types\] templates instances are left out[^\n]*\n((?:    .*\n)+)", log).captures[1], '\n'; keepempty = false)
        @test length(dropped) == 4
        for (n, why) in ("pt::Vec<double, 2>::Vec(double, double, double)" => "only for 3-vectors",
                         "pt::Vec<pt::Elem, 2>::Vec(pt::Elem, pt::Elem, pt::Elem)" => "only for 3-vectors",
                         "pt::Num<double>::mod(pt::Num<double> const&)" => "mod is only valid for integer types",
                         "pt::Result<double>::operator pt::no_conversion() &&" => "no viable conversion")
            @test (n, count(l -> occursin(n, l) && occursin("does not compile: ", l) && occursin(why, l), dropped)) == (n, 1)
        end
        dyn = RepliBuild.Compiler._runtime_defined_names(lib)
        for s in ("_ZNK2pt3VecIdLi2EE3getEi", "_ZN2pt3NumIdE3addERKS1_",
                  "_ZNK2pt6ResultIdE6get_orEd", "_ZN2pt3VecINS_4ElemELi2EE3setEiRKS1_", "_ZN2pt5WholeIiE4bumpEi",
                  "_ZNKSt6vectorISt10unique_ptrIiSt14default_deleteIiEESaIS3_EE4sizeEv")
            # libc++ mangles its containers in an inline namespace of its own.
            startswith(s, "_ZNKSt") && !any(n -> startswith(n, "_ZNKSt6vector"), dyn) && continue
            @test (s, s in dyn) == (s, true)
        end
        (wrapper, _) = logged(() -> RepliBuild.wrap(toml_path))
        r = run_isolated(`$(joinpath(@__DIR__, "partial_template_test", "probe.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["library_function", "constructors_and_members_that_compile", "a_static_assert_in_one_member",
                 "an_ill_formed_conversion", "an_element_type_from_another_header", "an_instance_compiled_whole"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
    end

    @testset "an entry whose class does not compile still stops the build" begin
        write_toml(["pt::Whole<int>", "pt::Nothere<int>"])
        @test_throws Exception redirect_stderr(() -> logged(() -> RepliBuild.build(toml_path)), devnull)
        @test occursin("template class pt::Nothere<int>;", unit())
    end
end
end # requires
