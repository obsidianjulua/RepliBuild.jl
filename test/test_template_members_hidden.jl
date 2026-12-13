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
# Toolchain-free. test_template_members_hidden_live.jl builds
# test/template_hidden_test.
# =============================================================================

using Test
using RepliBuild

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
        src = read(joinpath(pkgdir(RepliBuild), "src", "Builder", "Compiler.jl"), String)
        @test occursin("union!(forced, _template_instance_symbols(config))", src)
    end

end
