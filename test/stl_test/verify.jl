#!/usr/bin/env julia
# test/stl_test/verify.jl — Verify STL template wrapper pipeline
#
# Tests the full chain:
#   1. Template instantiation stub → DWARF emission
#   2. STL method detection → thunk dict generation
#   3. JIT thunk compilation → CppVector / CppString dispatch
#   4. User-facing API functions (make_ints, sum_vec, greet, string_len)

using Test
using Libdl
import RepliBuild

const SCRIPT_DIR = @__DIR__

# Load generated wrapper
wrapper_path = joinpath(SCRIPT_DIR, "julia", "StlTest.jl")
if !isfile(wrapper_path)
    error("Wrapper not found at $wrapper_path — run build+wrap first")
end

include(wrapper_path)
using .StlTest

@testset "STL Template Pipeline" begin

    # ── 1. CppVector{Cint} factory ──────────────────────────────────────────
    @testset "CppVector{Cint} lifecycle" begin
        v = StlTest.create_std_vector_int()
        @test v isa RepliBuild.STLWrappers.CppVector{Cint}
        @test length(v) == 0

        push!(v, Cint(10))
        push!(v, Cint(20))
        push!(v, Cint(30))
        @test length(v) == 3

        @test v[1] == 10
        @test v[2] == 20
        @test v[3] == 30

        empty!(v)
        @test length(v) == 0
    end

    # ── 2. CppString factory ────────────────────────────────────────────────
    @testset "CppString lifecycle" begin
        s = StlTest.create_std_basic_string_char()
        @test s isa RepliBuild.STLWrappers.CppString
        @test length(s) == 0
        @test String(s) == ""
    end

    # ── 3. make_ints (returns std::vector<int> by value) ────────────────────
    @testset "make_ints" begin
        # This exercises Tier 2 JIT for struct-return. A vector of plain data
        # comes back as a Julia vector, a copy of its elements (2026-12-07)...
        @test StlTest.make_ints(Cint(5)) == Cint[1, 2, 3, 4, 5]
        @test StlTest.sum_vec(StlTest.make_ints(Cint(5))) == 15
        # ...and under the name with `_held` as the C++ object, which has to
        # be ended and is held where C++ built it (2026-11-27); `raw[]` is its
        # bytes.
        raw = StlTest.make_ints_held(Cint(5))
        @test raw isa RepliBuild.CxxObjects.Owned{NTuple{24, UInt8}}
        # A populated vector has non-zero bytes (data pointer, size, capacity)
        @test any(!=(0x00), raw[])
        # The library reads it where it is, by reference, and by value (a copy).
        @test StlTest.sum_vec(raw) == 15
        RepliBuild.release!(raw)
        @test !RepliBuild.isalive(raw)
    end

    # ── 4. sum_vec (takes const std::vector<int>&) ──────────────────────────
    @testset "sum_vec" begin
        v = StlTest.create_std_vector_int()
        for i in 1:4
            push!(v, Cint(i))
        end
        result = StlTest.sum_vec(v)
        @test result == 10
    end

    # ── 5. string_len (takes const std::string&) ────────────────────────────
    @testset "string_len" begin
        s = StlTest.create_std_basic_string_char()
        # push chars to build "abc"
        for c in "abc"
            # push_back takes a char
        end
        # Empty string should have length 0
        @test StlTest.string_len(s) == 0
    end

    # ── 6. CppMap{Cint,Cint} factory ────────────────────────────────────────
    @testset "CppMap{Cint,Cint} lifecycle" begin
        m = StlTest.create_std_map_int_int()
        @test m isa RepliBuild.STLWrappers.CppMap{Cint,Cint}
        @test length(m) == 0
        @test isempty(m)

        # Insert via operator[]
        m[Cint(1)] = Cint(42)
        @test length(m) == 1
        @test !isempty(m)

        # Read back via at()
        @test m[Cint(1)] == 42

        # haskey
        @test haskey(m, Cint(1))
        @test !haskey(m, Cint(99))

        # Insert more
        m[Cint(2)] = Cint(100)
        m[Cint(3)] = Cint(200)
        @test length(m) == 3

        # delete!
        delete!(m, Cint(2))
        @test length(m) == 2
        @test !haskey(m, Cint(2))

        # empty!
        empty!(m)
        @test length(m) == 0
    end

    # ── 8. std::vector of a library record behind a typedef ─────────────────
    # `std::vector<stl_test::Pt64>` is listed; its members spell the element
    # `stl_test::Pt<long>`, and the factory is named after the entry as written.
    @testset "CppVector of a record behind a typedef" begin
        @test isdefined(StlTest, :create_std_vector_stl_test_Pt64)
        v = StlTest.create_std_vector_stl_test_Pt64()
        @test v isa RepliBuild.STLWrappers.CppVector{StlTest.Pt_long}
        @test length(v) == 0
        push!(v, StlTest.Pt_long(3, 6))
        push!(v, StlTest.Pt_long(4, 8))
        @test length(v) == 2
        @test v[1].x == 3 && v[2].y == 8
        @test StlTest.sum_pts_x(v) == 7
        raw = StlTest.make_pts_held(Cint(3))
        @test raw isa RepliBuild.CxxObjects.Owned{NTuple{24, UInt8}}
        # The same vector as Julia's own, of the wrapper's struct, and back.
        pts = StlTest.make_pts(Cint(3))
        @test pts isa Vector{StlTest.Pt_long} && length(pts) == 3
        @test StlTest.sum_pts_x(pts) == StlTest.sum_pts_x(raw)
        @test StlTest.sum_pts_x([StlTest.Pt_long(3, 6), StlTest.Pt_long(4, 8)]) == 7
    end

    # ── 7. map_lookup (takes const std::map<int,int>&) ───────────────────────
    @testset "map_lookup" begin
        m = StlTest.create_std_map_int_int()
        m[Cint(0)] = Cint(0)
        m[Cint(1)] = Cint(10)
        m[Cint(2)] = Cint(20)
        @test StlTest.map_lookup(m, Cint(1)) == 10
        @test StlTest.map_size(m) == 3
    end

    # ── 8. [wrap.rename]: `stl_test::scaled<long>` and `<double>` are `scaled` ──
    # The fixture's curated config (test/suites.jl) maps `stl_test_scaled_*`
    # to `scaled`. The derived names are bound NOWHERE; the two instantiations
    # form one overload set Julia dispatches on the first argument.
    @testset "renamed template instantiations" begin
        @test isdefined(StlTest, :scaled)
        @test !isdefined(StlTest, :stl_test_scaled_long)
        @test !isdefined(StlTest, :stl_test_scaled_double)
        @test :scaled in names(StlTest)
        @test length(methods(StlTest.scaled)) == 2
        @test StlTest.scaled(Clong(3), Cint(2)) == 6
        @test StlTest.scaled(1.5, Cint(4)) == 6.0
    end

end
