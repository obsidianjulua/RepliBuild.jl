# =============================================================================
# The members a [types] templates entry instantiates, under hidden visibility
# (2026-12-13)
#
# The templates unit's `template class T;` defines every member of a listed
# specialization, and under `[compile] visibility = "hidden"` the compile
# hid each one: in the library as a local symbol, never in the dynamic
# table, so never in the wrapper (Imath's `Vec3<double>::length2` and the
# rest; the wrap report told the recipe to list the specialization, which it
# had). The build now reads the unit's IR for the definitions its explicit
# instantiations make (`weak_odr`, never the `linkonce_odr` of what it only
# instantiates on the way) that the compile hid, writes them beside the unit
# and makes them exportable at link with the forced and instantiated sets
# (Compiler._hidden_explicit_instantiations,
# record_template_instance_symbols!, _template_instance_symbols).
#
# And an instance only that unit names is declared, by the DWARF, in that
# unit and no header, so the forced unit had no header for its rows; every
# generated unit now asks one function for a record's headers
# (Compiler._record_unit_headers): `[types] template_headers` where the
# templates unit is among them.
#
# Toolchain-free. test_template_members_hidden_live.jl builds
# test/template_hidden_test.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const _TH = RepliBuild.Compiler
const _THC = RepliBuild.ConfigurationManager

# The templates unit's IR for `template class th::Acc<double>;` under
# -fvisibility=hidden, as clang 23 writes it (lines cut after the name).
const _TH_IR = """
@_ZN2th3AccIdEC1Ed = weak_odr hidden unnamed_addr alias void (ptr, double), ptr @_ZN2th3AccIdEC2Ed
define weak_odr hidden void @_ZN2th3AccIdEC2Ed(ptr noundef %0, double noundef %1) unnamed_addr #0 comdat {
define weak_odr hidden noundef double @_ZNK2th3AccIdE5twiceEv(ptr noundef %0) local_unnamed_addr #1 comdat align 2 {
define linkonce_odr hidden noundef double @_ZN2th8add_selfIdEET_S1_(double noundef %0) local_unnamed_addr #0 comdat {
define weak_odr noundef double @_ZNK2th3AccIdE3getEv(ptr noundef %0) local_unnamed_addr #0 comdat align 2 {
define weak_odr hidden void @_ZN16replibuild_force3tagIN2th3AccIdEELi0EEEvPT_(ptr noundef %0) local_unnamed_addr #0 comdat {
define weak_odr hidden noundef i64 @_ZNKSt6vectorIiSaIiEE4sizeEv(ptr noundef %0) local_unnamed_addr #0 comdat align 2 {
define weak_odr hidden noundef i64 @_ZNKSt3__16vectorIiNS_9allocatorIiEEE4sizeEv(ptr noundef %0) #0 comdat align 2 {
define weak_odr hidden noundef i64 @_ZNKSs4sizeEv(ptr noundef %0) #0 comdat align 2 {
define internal void @_ZN12_GLOBAL__N_118replibuild_force_1Ev() #0 {
@_ZN2th3AccIdE5countE = weak_odr hidden global i32 0, comdat, align 4
declare double @_ZN2th3otherEd(double)
"""

@testset "[types] templates members under hidden visibility" begin

    @testset "the hidden definitions the explicit instantiations make, read off the IR" begin
        mktempdir() do dir
            ir = joinpath(dir, "replibuild_templates.cpp-0.ll")
            write(ir, _TH_IR)
            got = _TH._hidden_explicit_instantiations(ir)
            # The members (and the constructor's C1 alias); not the function
            # template a member calls (linkonce_odr), not a member the compile
            # left visible, not RepliBuild's tag, not the standard library's
            # (std::, std::__1::, the `Ss` abbreviation), not an internal
            # helper, a variable or a declaration.
            @test got == ["_ZN2th3AccIdEC1Ed", "_ZN2th3AccIdEC2Ed", "_ZNK2th3AccIdE5twiceEv"]
        end
    end

    @testset "the sidecar: written from the unit's IR, read at link, removed with no unit" begin
        mktempdir() do dir
            toml = joinpath(dir, "replibuild.toml")
            write(toml, """
            [project]
            name = "th"
            root = "$(escape_string(dir))"

            [wrap]
            language = "cpp"

            [types]
            templates = ["th::Acc<double>"]
            """)
            cfg = _THC.load_config(toml)
            unit = joinpath(_TH.get_cache_path(cfg), "replibuild_templates.cpp")
            src = joinpath(dir, "lib.cpp")
            ir = _TH._ir_output_path(_TH.get_build_path(cfg), unit)
            mkpath(dirname(ir))
            write(ir, _TH_IR)
            redirect_stdout(devnull) do
                @test _TH.record_template_instance_symbols!(cfg, [src, unit]) ==
                      ["_ZN2th3AccIdEC1Ed", "_ZN2th3AccIdEC2Ed", "_ZNK2th3AccIdE5twiceEv"]
            end
            @test isfile(_TH._template_symbols_path(cfg))
            @test _TH._template_instance_symbols(cfg) ==
                  Set(["_ZN2th3AccIdEC1Ed", "_ZN2th3AccIdEC2Ed", "_ZNK2th3AccIdE5twiceEv"])
            # A build without the unit removes a stale sidecar.
            @test _TH.record_template_instance_symbols!(cfg, [src]) == String[]
            @test !isfile(_TH._template_symbols_path(cfg))
            @test isempty(_TH._template_instance_symbols(cfg))
        end
    end

    @testset "made exportable as the forced definitions are: hidden dropped, dllexport on PE" begin
        syms = Set(["_ZN2th3AccIdEC1Ed", "_ZNK2th3AccIdE5twiceEv"])
        lines = split(_TH_IR, '\n')
        alias = lines[1]
        twice = lines[3]
        @test _TH._export_global_line(alias, syms; pe = false) ==
              "@_ZN2th3AccIdEC1Ed = weak_odr unnamed_addr alias void (ptr, double), ptr @_ZN2th3AccIdEC2Ed"
        @test startswith(_TH._export_global_line(twice, syms; pe = false),
                         "define weak_odr noundef double @_ZNK2th3AccIdE5twiceEv(")
        @test startswith(_TH._export_global_line(twice, syms; pe = true),
                         "define weak_odr dso_local dllexport noundef double @_ZNK2th3AccIdE5twiceEv(")
        # What is not in the set stays hidden.
        @test _TH._export_global_line(lines[4], syms; pe = false) == lines[4]
        # create_library unions the sidecar with the forced and instantiated sets.
        src = compiler_source()
        @test occursin("union!(forced, _template_instance_symbols(config))", src)
    end

    @testset "one rule for a record's headers, asked by every generated unit" begin
        tu = "/p/.replibuild_cache/replibuild_templates.cpp"
        hdr = "/p/include/th/th.hpp"
        @test _TH._record_unit_headers([tu], ["th/th.hpp", "<vector>"]) == ["th/th.hpp", "<vector>"]
        @test _TH._record_unit_headers([tu, hdr], ["th/th.hpp"]) == ["th/th.hpp", hdr]
        # A record a header declares, and a recipe with no template_headers: as before.
        @test _TH._record_unit_headers([hdr], ["th/th.hpp"]) == [hdr]
        @test _TH._record_unit_headers([tu], String[]) == String[]
        # The ownership unit's answer is the same function's.
        OU = RepliBuild.OwnershipUnit
        for (d, t) in (([tu], ["a.h"]), ([tu, hdr], ["a.h"]), ([hdr], ["a.h"]), ([tu], String[]))
            @test OU._record_headers(d, t) == _TH._record_unit_headers(d, t)
        end

        # The forced unit's plans, for a record only the templates unit declares.
        sd = Dict{String,Any}("Q" => Dict{String,Any}("kind" => "class", "byte_size" => 16, "decl_files" => [tu]))
        row(sym) = Dict{String,Any}("symbol" => sym, "accessibility" => "public", "artificial" => false,
                                    "deleted" => false, "virtual" => false, "pure" => false)
        ra = Dict{String,Any}("Q" => Dict{String,Any}(
            "constructors" => [row("_ZN2th1QC4Edd")],
            "methods" => [row("_ZN2th1QC4Edd"), row("_ZNK2th1Q5clampEdd")]))
        dm = Dict("_ZN2th1QC4Edd" => "th::Q::Q(double, double)",
                  "_ZNK2th1Q5clampEdd" => "th::Q::clamp(double, double) const")
        demangle = s -> get(dm, s, nothing)
        th = ["th/th.hpp"]
        c0 = _TH._inline_constructor_plan(sd, ra, Any[], String[]; demangle = demangle)
        @test isempty(c0["forced"]) && occursin("declared in no header", only(c0["skipped"])["reason"])
        c1 = _TH._inline_constructor_plan(sd, ra, Any[], String[]; demangle = demangle, template_headers = th)
        @test [f["headers"] for f in c1["forced"]] == [th] && isempty(c1["skipped"])
        m1 = _TH._inline_method_plan(sd, ra, Any[], String[]; demangle = demangle, template_headers = th)
        @test [(f["symbol"], f["headers"]) for f in m1["forced"]] == [("_ZNK2th1Q5clampEdd", th)]
        @test isempty(_TH._default_argument_plan(sd, ra, Any[], String[]; demangle = demangle)["candidates"])
        d1 = _TH._default_argument_plan(sd, ra, Any[], String[]; demangle = demangle, template_headers = th)
        @test !isempty(d1["candidates"]) && all(r -> r["headers"] == th, d1["candidates"])
        @test isempty(_TH._heap_constructor_plan(sd, ra, Any[], String[]; demangle = demangle)["candidates"])
        h1 = _TH._heap_constructor_plan(sd, ra, Any[], String[]; demangle = demangle, template_headers = th)
        @test !isempty(h1["candidates"]) && all(r -> r["headers"] == th, h1["candidates"])
    end
end
