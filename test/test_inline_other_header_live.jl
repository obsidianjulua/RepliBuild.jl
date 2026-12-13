# =============================================================================
# Inline members defined in a header other than their class's, live (2026-12-13)
#
# yaml-cpp declares `YAML::Node` in node/node.h and defines its members,
# `inline`, in node/impl.h, which declares no type; abseil's and folly's
# `-inl.h` are the same shape. The library is built at -O2 and inlines every
# use, so no symbol is left. The generated units included only the header
# DWARF saw the class declared in: every member was skipped, and the
# ownership unit's row named a destructor defined nowhere, so its relink
# failed and every type it could have ended went with it.
#
# test/inline_other_header_test, at -O2, no [wrap] shim_headers:
#
#   Widget  widget.h + widget_impl.h (includes widget.h): every member bound,
#           make() returns a held object that is ended.
#   Knob    knob.h + inl_knob.h, which does not include knob.h and sorts
#           before it: included after it, the members are bound.
#   Dial    dial.h + dial_impl.h, which needs dial_config.h first: left out,
#           its members skipped naming it.
#   Lamp    lamp.h + lamp_impl.h, which defines a variable for one unit: left
#           out, its members skipped naming it.
#
# Needs libJLCS and clang++.
# =============================================================================

using Test
using RepliBuild
using Logging

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const IOH_DIR = joinpath(@__DIR__, "inline_other_header_test")

if requires("inline members defined in another header, live", :libJLCS, :clangxx)
@testset "Inline members defined in another header, live" begin
    for d in ("build", "julia", ".replibuild_cache", ".debug")
        p = joinpath(IOH_DIR, d)
        ispath(p) && RepliBuild._rm_tree(p)
    end
    toml_path = joinpath(IOH_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "inline_other_header"
    root = "$(escape_string(IOH_DIR))"

    [compile]
    flags = ["-std=c++17", "-O2", "-fPIC"]
    source_files = ["$(escape_string(joinpath(IOH_DIR, "lib.cpp")))"]
    include_dirs = ["$(escape_string(IOH_DIR))"]

    [link]
    enable_lto = false
    optimization_level = "2"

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

    build_log = mktemp() do path, io
        # Warnings too: a unit the library did not build with says so there.
        redirect_stdout(io) do
            with_logger(() -> RepliBuild.build(toml_path), ConsoleLogger(io))
        end
        close(io)
        read(path, String)
    end
    wrap_log = mktemp() do path, io
        redirect_stdout(io) do
            RepliBuild.wrap(toml_path)
        end
        close(io)
        read(path, String)
    end
    wrapper = joinpath(IOH_DIR, "julia", "InlineOtherHeader.jl")
    @test isfile(wrapper)
    code = read(wrapper, String)
    md = RepliBuild._read_json(joinpath(IOH_DIR, "julia", "compilation_metadata.json"))
    hdr(name) = replace(joinpath(IOH_DIR, name), '\\' => '/')
    sd = md["struct_definitions"]

    @testset "the build found where each class's members are defined" begin
        @test get(sd["Widget"], "member_definition_files", nothing) == [hdr("widget_impl.h")]
        @test get(sd["Knob"], "member_definition_files", nothing) == [hdr("inl_knob.h")]
        @test get(sd["Dial"], "member_definition_files", nothing) == [hdr("dial_impl.h")]
        @test get(sd["Lamp"], "member_definition_files", nothing) == [hdr("lamp_impl.h")]
        @test sd["Widget"]["decl_files"] == [hdr("widget.h")]
    end

    @testset "both units built, the forced unit with the headers that define" begin
        @test !occursin("did not build with RepliBuild's forced unit", build_log)
        @test !occursin("did not build with RepliBuild's ownership unit", build_log)
        unit = read(joinpath(IOH_DIR, ".replibuild_cache", "replibuild_ctors.cpp"), String)
        inc(h) = findfirst("#include \"$(hdr(h))\"", unit)
        @test inc("widget_impl.h") !== nothing && inc("inl_knob.h") !== nothing
        # A header that only defines members comes after the class's own,
        # wherever it sorts.
        @test first(inc("inl_knob.h")) > first(inc("knob.h"))
        @test first(inc("widget_impl.h")) > first(inc("widget.h"))
        @test inc("dial_impl.h") === nothing && inc("lamp_impl.h") === nothing
        @test occursin("left out 1 header(s) that define functions with external linkage", build_log) &&
              occursin("lamp_impl.h", build_log)
    end

    forced = Set(String(f["symbol"]) for f in md["inline_methods"]["forced"] if get(f, "emitted", false) == true)
    skipped = Dict(String(s["symbol"]) => String(s["reason"])
                   for s in vcat(md["inline_methods"]["skipped"], md["inline_constructors"]["skipped"]))

    @testset "members found are defined, members not found say what to do" begin
        for sym in ("_ZNK2ih6Widget3getEv", "_ZN2ih6Widget3setEi", "_ZNK2ih6Widget11shared_withERKS0_",
                    "_ZN2ih4Knob4turnEi", "_ZNK2ih4Knob8positionEv")
            @test (sym, sym in forced) == (sym, true)
        end
        d = get(skipped, "_ZNK2ih4Dial4readEv", "")
        @test occursin("its body is in `$(hdr("dial_impl.h"))`, which the unit leaves out", d) &&
              occursin("kDialScale", d)
        l = get(skipped, "_ZNK2ih4Lamp4glowEv", "")
        @test occursin("its body is in `$(hdr("lamp_impl.h"))`, which the unit leaves out", l) &&
              occursin("ih::lamps_lit", l)
    end

    @testset "the ownership unit ends Widget" begin
        @test get(get(md["ownership"]["types"], "Widget", Dict()), "ends", nothing) == true
    end

    @testset "the wrapper binds the members and holds what make() returns" begin
        for f in ("ih_Widget_get", "ih_Widget_set", "ih_Widget_shared_with", "ih_Widget_destroy_Widget",
                  "ih_Knob_turn", "ih_Knob_position")
            @test (f, occursin("\nfunction $f(", code)) == (f, true)
        end
        body(f) = (k = findfirst("\nfunction $f(", code); k === nothing ? "" :
                   code[first(k):something(findnext("\nend\n", code, last(k)), last(k):last(k))[end]])
        @test !occursin("nothing ends it", body("ih_make"))
    end

    @testset "called through the wrapper, from a child" begin
        r = run_isolated(`$(joinpath(IOH_DIR, "probe_inline_other_header.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["members_from_the_other_header", "members_from_a_header_that_follows",
                 "returned_objects_are_ended", "unreachable_members_unbound"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
    end
end
end # requires
