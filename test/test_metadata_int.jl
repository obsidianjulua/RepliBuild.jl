# =============================================================================
# One reading of a number the metadata holds
#
# A record's `byte_size` is the text the DWARF dump printed (`"0x18"`), a
# member's `size` and `offset` are JSON integers, and a size nothing recorded
# is `nothing`. That reading was written thirteen times, each with its own
# `try`, under three different answers for "no number" (0, -1, nothing).
# `RepliBuild._metadata_int` is the one place it is decided now, and the three
# helpers that had names keep them and their answers.
# =============================================================================

using Test
using RepliBuild

@testset "_metadata_int: one reading of a metadata number" begin
    int = RepliBuild._metadata_int

    @testset "the three forms the metadata writes" begin
        @test int("0x18") === 24
        @test int("0X18") === 24
        @test int("24") === 24
        @test int("0") === 0
        @test int(24) === 24
        @test int(Int32(24)) === 24
        @test int(UInt8(7)) === 7
        @test int(SubString("x 0x10 y", 3, 6)) === 16     # a regex capture
        @test int(" 12 ") === 12
        @test int("-4") === -4
    end

    @testset "what states no number is the caller's default" begin
        for junk in (nothing, "", "0x", "abc", "1.5", "1e3", true, false, 1.5, :sym, Any[])
            @test (junk, int(junk)) === (junk, nothing)
            @test (junk, int(junk, 0)) === (junk, 0)
            @test (junk, int(junk, -1)) === (junk, -1)
        end
        # An integer too wide for `Int` is no size either, and is not a throw.
        @test int(big(2)^80) === nothing
        @test int("99999999999999999999999", 0) === 0
    end

    @testset "the named helpers keep their answers" begin
        G = RepliBuild.JLCSIRGenerator
        num = G.StructGen._parse_num
        hex = G.ArrayViewGen._parse_int_maybe_hex
        orz = RepliBuild.Wrapper._parse_int_or_hex

        @test num("0x10") === 16
        @test num(16) === 16
        @test num(nothing) === nothing
        @test num("") === nothing
        @test num("nope") === nothing

        @test hex("0x10") === 16
        @test hex(16) === 16
        @test hex("nope") === -1
        @test hex(nothing) === -1

        @test orz("0X10") === 16
        @test orz(16) === 16
        @test orz("nope") === 0
        @test orz(nothing) === 0
    end

    @testset "a record's size is read from each form" begin
        SG = RepliBuild.JLCSIRGenerator.StructGen
        rec(bs) = Dict{String,Any}("kind" => "struct", "byte_size" => bs,
                                   "members" => Any[Dict{String,Any}("name" => "a", "c_type" => "int",
                                                                     "size" => 4, "offset" => 0),
                                                    Dict{String,Any}("name" => "b", "c_type" => "int",
                                                                     "size" => 4, "offset" => 4)])
        @test SG.is_struct_packed(rec("0x8"))
        @test SG.is_struct_packed(rec("8"))
        @test SG.is_struct_packed(rec(8))
        # No size recorded: not a record the members can be said to tile.
        @test !SG.is_struct_packed(rec(nothing))
        @test !SG.is_struct_packed(rec("0x0"))
        @test !SG.is_struct_packed(rec("0xc"))
    end
end
