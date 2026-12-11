#!/usr/bin/env julia
# test/test_forced_unit_reach.jl — which rows of the forced unit reach a symbol
# nothing the library loads with defines (Compiler._unit_reach), decided from
# the unit's IR before the relink: a row whose definition reaches one is
# skipped, every other row stays. Toolchain-free: synthetic IR and readelf /
# ldconfig text. test_graph_units_live.jl builds a library that has such a
# row, alone and in a graph.

using Test
using RepliBuild

const FR = RepliBuild.Compiler

# A unit's IR, the shapes the reader meets: an inline member calling one
# declared and defined nowhere (MathCore's IntRndm/IntRndm_impl), an inline
# member that calls nothing, a constructor the unit only declares, a global
# whose initializer names a function, a weak declaration, the start files'
# `__dso_handle`, a compiler builtin and an intrinsic.
const FR_IR = """
@vt = linkonce_odr constant { ptr } { ptr @_ZN1G4slotEv }
@ext = external global i32
@w_ref = external global ptr
@"quoted.name" = internal global i32 0

define linkonce_odr i32 @_ZNK1G5twiceEv(ptr %this) {
entry:
  %0 = call i32 @_ZNK1G9read_implEv(ptr %this)
  %1 = mul i32 %0, 2
  ret i32 %1
}

define linkonce_odr i32 @_ZNK1G4readEv(ptr %this) {
entry:
  %0 = load i32, ptr %this
  call void @llvm.memcpy.p0.p0.i64(ptr null, ptr null, i64 0, i1 false)
  %1 = call i128 @__udivti3(i128 0, i128 1)
  ret i32 %0
}

define linkonce_odr void @_ZN1G4slotEv() {
  ret void
}

define internal void @ctor_go(ptr %p) {
  call void @_ZN1TC1EPS_(ptr %p, ptr %p)
  ret void
}

define linkonce_odr i32 @_ZNK1G4viaEv(ptr %this) {
  %v = load ptr, ptr @vt
  %d = load ptr, ptr @__dso_handle
  call void @weakfn()
  ret i32 0
}

define void @_ZN18replibuild_default2d0EPK1G(ptr %self) {
  %0 = call i32 @_ZNK1G5twiceEv(ptr %self)
  ret void
}

declare i32 @_ZNK1G9read_implEv(ptr)
declare void @_ZN1TC1EPS_(ptr, ptr)
declare extern_weak void @weakfn()
declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
declare i128 @__udivti3(i128, i128)
"""

@testset "Forced unit: rows that reach an undefined symbol" begin
    dir = mktempdir()
    ir = joinpath(dir, "unit.ll")
    write(ir, FR_IR)

    @testset "the unit's symbol graph" begin
        (defined, declared, weak) = FR._ir_symbol_graph(ir)
        @test defined["_ZNK1G5twiceEv"] == ["_ZNK1G9read_implEv"]
        @test defined["vt"] == ["_ZN1G4slotEv"]                     # a global's initializer
        @test haskey(defined, "quoted.name")
        @test "_ZNK1G9read_implEv" in declared && "ext" in declared && "weakfn" in declared
        @test weak == Set(["weakfn"])
        @test !haskey(defined, "ext")
        @test "_ZNK1G9read_implEv" in defined["_ZN18replibuild_default2d0EPK1G"] ||
              "_ZNK1G5twiceEv" in defined["_ZN18replibuild_default2d0EPK1G"]
        # What a library's own IR defines, aliases and hidden ones included.
        lib = joinpath(dir, "lib.ll")
        write(lib, """
            @g = hidden global i32 0
            @e = external global i32
            @_ZN1TC1Ei = hidden unnamed_addr alias void (ptr, i32), ptr @_ZN1TC2Ei
            define hidden void @_ZN1TC2Ei(ptr %p, i32 %v) {
              ret void
            }
            declare void @only_declared()
            """)
        @test FR._ir_defined_symbols([lib]) == Set(["g", "_ZN1TC1Ei", "_ZN1TC2Ei"])
    end

    @testset "one question for every row" begin
        graph = FR._ir_symbol_graph(ir)
        reach = FR._unit_reach(graph, Set{String}())
        # A member whose definition calls one defined nowhere.
        @test reach(["_ZNK1G5twiceEv"]) == "_ZNK1G9read_implEv"
        # ...and a default-argument call of it, through the unit.
        @test reach(["_ZN18replibuild_default2d0EPK1G"]) == "_ZNK1G9read_implEv"
        # A member that calls only an intrinsic and a compiler builtin.
        @test reach(["_ZNK1G4readEv"]) === nothing
        # A constructor the unit only declares, defined nowhere.
        @test reach(["_ZN1TC1EPS_", "_ZN1TC2EPS_"]) == "_ZN1TC1EPS_"
        # Weak, the start files' symbol, and a global the unit defines.
        @test reach(["_ZNK1G4viaEv"]) === nothing
        # A root the unit neither defines nor declares (the guard declined it).
        @test reach(["_ZN1XC1Ev"]) === nothing
        # What the library defines (hidden included) or loads with is provided.
        provided = FR._unit_reach(graph, Set(["_ZNK1G9read_implEv", "_ZN1TC1EPS_"]))
        @test provided(["_ZNK1G5twiceEv"]) === nothing
        @test provided(["_ZN1TC1EPS_"]) === nothing
    end

    @testset "the rows a failed relink names" begin
        plan = Dict{String,Any}("forced" => Any[Dict{String,Any}("class" => "T", "symbol" => "_ZN1TC4EPS_")])
        mplan = Dict{String,Any}("forced" => Any[Dict{String,Any}("class" => "G", "symbol" => "_ZNK1G5twiceEv"),
                                                Dict{String,Any}("class" => "G", "symbol" => "_ZNK1G4readEv")])
        dplan = Dict{String,Any}("bound" => Any[Dict{String,Any}("shim" => "_ZN18replibuild_default2d0EPK1G",
                                                                "demangled" => "G::twice()")])
        why = "/x/libg.so: undefined symbol: _ZNK1G9read_implEv"
        rows = FR._forced_rows_reaching(ir, plan, mplan, dplan, why)
        @test length(rows) == 2 && "G::twice()" in rows && !any(occursin("read()", r) for r in rows)
        @test FR._forced_rows_reaching(ir, plan, mplan, dplan, "relocation error") == String[]
        @test length(FR._forced_rows_reaching(ir, plan, mplan, dplan, "undefined symbol: _ZN1TC1EPS_")) == 1
    end

    @testset "where a library's dependencies are, from its dynamic section" begin
        dyn = """
             0x0000000000000001 (NEEDED)             Shared library: [libCore.so]
             0x0000000000000001 (NEEDED)             Shared library: [libstdc++.so.6]
             0x000000000000001d (RUNPATH)            Library runpath: [\$ORIGIN:\$ORIGIN/../../Core/lib:/opt/x]
            """
        @test FR._needed_sonames(dyn) == ["libCore.so", "libstdc++.so.6"]
        @test FR._runpath_dirs(dyn, "/g/RIO/lib") == ["/g/RIO/lib", "/g/RIO/lib/../../Core/lib", "/opt/x"]
        @test FR._runpath_dirs(" 0x000f (RPATH)  Library rpath: [\${ORIGIN}/a]", "/o") == ["/o/a"]
        @test FR._runpath_dirs("no dynamic section", "/o") == String[]
        ld = """
            1234 libs found in cache `/etc/ld.so.cache'
            	libm.so.6 (libc6) => /usr/lib32/libm.so.6
            	libm.so.6 (libc6,x86-64) => /usr/lib/libm.so.6
            	libfoo.so (libc6) => /usr/lib32/libfoo.so
            	libbar.so.1 (libc6,AArch64) => /usr/lib/aarch64/libbar.so.1
            """
        p = FR._ldconfig_paths(ld; arch = :x86_64)
        @test p["libm.so.6"] == "/usr/lib/libm.so.6"
        @test p["libfoo.so"] == "/usr/lib32/libfoo.so"            # only another architecture's: the first
        @test FR._ldconfig_paths(ld; arch = :aarch64)["libbar.so.1"] == "/usr/lib/aarch64/libbar.so.1"
    end

    @testset "what the static linker and the toolchain supply" begin
        for n in ("__dso_handle", "_GLOBAL_OFFSET_TABLE_", "__start_sec", "__stop_sec", "llvm.memcpy.p0", "__udivti3")
            @test (n, FR._linker_provided(n)) == (n, true)
        end
        for n in ("_ZNK1G9read_implEv", "_ZN1TC1EPS_", "memcpy")
            @test (n, FR._linker_provided(n)) == (n, false)
        end
    end
end
