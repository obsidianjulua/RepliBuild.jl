# =============================================================================
# A member another unit only calls keeps its access (2026-12-31)
#
# An optimized unit that calls a member of a class it does not define makes a
# declaration of that member for the call, with no access. llvm-link keeps the
# first declaration it reads of a member of a class, so with that unit first a
# public member's declaration in the library's DWARF states nothing, and in a
# `class` that reads as private (POCO's RegularExpression::match, jsoncpp's
# Value::asString). Everything that asks for a public member passed it over.
#
# Toolchain-free: the reading of the IR's declarations and the repair of the
# metadata's rows on lines clang 23.1.7 wrote for test/call_site_decl_test, and
# the parser on a dump holding both declarations, in both orders and through
# both forms of the attribute. test_call_site_decl_live.jl builds the fixture.
# =============================================================================

using Test
using RepliBuild

const _CS = RepliBuild.Compiler

# As printed for the linked module (user.cpp first) and for re.cpp's own.
_cs_sub(n, sym, line, rest) = "!$n = !DISubprogram(name: \"m\", linkageName: \"$sym\", scope: !7, file: !8, line: $line, type: !9, $rest)"
const CS_CALL = "flags: DIFlagPrototyped, spFlags: DISPFlagOptimized"
_cs_decl(line, access) = "scopeLine: $line, flags: $(access)DIFlagPrototyped, spFlags: DISPFlagOptimized"
const CS_LINKED = join([
    _cs_sub(1, "_ZNK2cs2RE5matchEi", 11, CS_CALL),
    _cs_sub(2, "_ZNK2cs2RE4findEi", 12, _cs_decl(12, "DIFlagPublic | ")),
    _cs_sub(3, "_ZNK2cs2RE7guardedEi", 17, CS_CALL),
    _cs_sub(4, "_ZNK2cs2RE6secretEi", 19, CS_CALL),
    _cs_sub(5, "_ZNK2cs2RE5quietEi", 20, _cs_decl(20, "")),
    _cs_sub(6, "_ZNK2cs3Box6hiddenEi", 33, CS_CALL),
    _cs_sub(7, "_ZNK2cs2RE6nobodyEi", 21, CS_CALL),
    # A definition states no access whatever its declaration does.
    "!8 = distinct " * _cs_sub(0, "_ZNK2cs2RE4findEi", 40, "scopeLine: 40, flags: DIFlagPrototyped, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !1, declaration: !2")[6:end],
    "define i32 @_ZNK2cs2RE4findEi(ptr %0, i32 %1) !dbg !8 {",
], "\n") * "\n"
const CS_UNIT = join([
    _cs_sub(1, "_ZNK2cs2RE5matchEi", 11, _cs_decl(11, "DIFlagPublic | ")),
    _cs_sub(2, "_ZNK2cs2RE4findEi", 12, _cs_decl(12, "DIFlagPublic | ")),
    _cs_sub(3, "_ZNK2cs2RE7guardedEi", 17, _cs_decl(17, "DIFlagProtected | ")),
    _cs_sub(4, "_ZNK2cs2RE6secretEi", 19, _cs_decl(19, "")),
    _cs_sub(5, "_ZNK2cs2RE5quietEi", 20, _cs_decl(20, "")),
    _cs_sub(6, "_ZNK2cs3Box6hiddenEi", 33, _cs_decl(33, "DIFlagPrivate | ")),
], "\n") * "\n"

_cs_row(sym, access) = Dict{String,Any}("symbol" => sym, "accessibility" => access)
_cs_abi() = Dict{String,Any}(
    "RE" => Dict{String,Any}("methods" => [_cs_row("_ZNK2cs2RE$(s)Ei", a) for (s, a) in
        ("5match" => "private", "4find" => "public", "7guarded" => "private",
         "6secret" => "private", "5quiet" => "private", "6nobody" => "private")]),
    "Box" => Dict{String,Any}("methods" => [_cs_row("_ZNK2cs3Box6hiddenEi", "public")]),
    "Plain" => Dict{String,Any}("byte_size" => 4))
_cs_access(abi) = Dict(r["symbol"] => r["accessibility"] for e in values(abi) for r in get(e, "methods", []))

@testset "a member declared for a call" begin
    mktempdir() do dir
        linked = joinpath(dir, "linked.ll"); write(linked, CS_LINKED)
        caller = joinpath(dir, "user.ll")
        write(caller, join((l for l in split(CS_LINKED, '\n') if occursin(CS_CALL, l)), "\n") * "\n")
        definer = joinpath(dir, "re.ll"); write(definer, CS_UNIT)

        @testset "what the IR's declarations say" begin
            d = _CS._member_declarations([linked])
            @test d == Dict("_ZNK2cs2RE5matchEi" => :unstated, "_ZNK2cs2RE4findEi" => :public,
                            "_ZNK2cs2RE7guardedEi" => :unstated, "_ZNK2cs2RE6secretEi" => :unstated,
                            "_ZNK2cs2RE5quietEi" => :default, "_ZNK2cs3Box6hiddenEi" => :unstated,
                            "_ZNK2cs2RE6nobodyEi" => :unstated)
            # The unit order never decides: the class's own declaration wins.
            both = _CS._member_declarations([caller, definer])
            @test both == _CS._member_declarations([definer, caller])
            @test both["_ZNK2cs2RE5matchEi"] === :public
            @test both["_ZNK2cs2RE7guardedEi"] === :protected
            @test both["_ZNK2cs2RE6secretEi"] === :default
            @test both["_ZNK2cs3Box6hiddenEi"] === :private
            # An implicit member has neither line nor scopeLine, and is no call's.
            implicit = joinpath(dir, "implicit.ll")
            write(implicit, "!1 = !DISubprogram(name: \"A\", linkageName: \"_ZN1AC4Ev\", scope: !7, type: !9, flags: DIFlagArtificial | DIFlagPrototyped, spFlags: 0)\n")
            @test _CS._member_declarations([implicit]) == Dict("_ZN1AC4Ev" => :default)
            @test isempty(_CS._member_declarations([joinpath(dir, "absent.ll")]))
        end

        @testset "each member gets its class's word" begin
            want = Dict("_ZNK2cs2RE5matchEi" => "public", "_ZNK2cs2RE4findEi" => "public",
                        "_ZNK2cs2RE7guardedEi" => "protected", "_ZNK2cs2RE6secretEi" => "private",
                        "_ZNK2cs2RE5quietEi" => "private", "_ZNK2cs3Box6hiddenEi" => "private",
                        # No unit declares it with its class: the DWARF's reading stays.
                        "_ZNK2cs2RE6nobodyEi" => "private")
            for units in ([caller, definer], [definer, caller])
                abi = _CS._restore_member_access!(_cs_abi(), [linked], units)
                @test _cs_access(abi) == want
                @test [r["symbol"] for e in values(abi) for r in get(e, "methods", []) if haskey(r, "access_unstated")] ==
                      ["_ZNK2cs2RE6nobodyEi"]
            end
            # Linked with the defining unit first nothing is lost, and nothing changes.
            @test _CS._restore_member_access!(_cs_abi(), [definer], [caller, definer]) == _cs_abi()
        end
    end
end

@testset "a member of unstated access is the compiler's to judge" begin
    defs = Dict{String,Any}("K" => Dict{String,Any}("kind" => "class", "byte_size" => 4, "members" => [], "scope" => "",
                                                    "decl_files" => ["/p/include/k.h"]))
    row(sym, access; more...) = Dict{String,Any}("symbol" => sym, "accessibility" => access, "artificial" => false,
                                                 "deleted" => false, "virtual" => false,
                                                 (String(k) => v for (k, v) in more)...)
    abi = Dict{String,Any}("K" => Dict{String,Any}("methods" => [
        row("_ZNK1K1fEii", "public"), row("_ZNK1K1gEii", "private"),
        row("_ZNK1K1hEii", "private"; access_unstated = true),
        # A constructor's call names a variant; its own declaration has the row.
        row("_ZN1KC1Ei", "private"; access_unstated = true)]))
    names = Dict("_ZNK1K1fEii" => "K::f(int, int) const", "_ZNK1K1gEii" => "K::g(int, int) const",
                 "_ZNK1K1hEii" => "K::h(int, int) const", "_ZN1KC1Ei" => "K::K(int)")
    syms = [Dict("mangled" => s) for s in keys(names)]
    plan = _CS._default_argument_plan(defs, abi, syms, String[]; demangle = s -> get(names, s, nothing))
    @test sort(unique(String[r["symbol"] for r in plan["candidates"]])) == ["_ZNK1K1fEii", "_ZNK1K1hEii"]
end

# A dump with two copies of one class's member declaration, one stating nothing
# (a unit that only calls it), and a member nobody states.
_cs_member(off, name, sym, attrs) = """
 <2><$off>: Abbrev Number: 3 (DW_TAG_subprogram)
    <$off>   DW_AT_linkage_name: (indexed string: 0x5): $sym
    <$off>   DW_AT_name        : (indexed string: 0x6): $name
    <$off>   DW_AT_declaration : 1
    <$off>   DW_AT_external    : 1
$attrs <3><$(off)f>: Abbrev Number: 0
"""
_cs_unit(base, tag, size, members) = """
 <0><$(base)0>: Abbrev Number: 1 (DW_TAG_compile_unit)
    <$(base)1>   DW_AT_name        : (indexed string: 0x1): u$base.cpp
 <1><$(base)2>: Abbrev Number: 2 (DW_TAG_$(tag)_type)
    <$(base)3>   DW_AT_name        : (indexed string: 0x2): K
$size$members <2><$(base)9>: Abbrev Number: 0
 <1><$(base)a>: Abbrev Number: 0
"""
const CS_PUBLIC = "    <1>   DW_AT_accessibility: 1\t(public)\n"
const CS_VIRTUAL = "    <1>   DW_AT_virtuality  : 1\t(virtual)\n    <1>   DW_AT_vtable_elem_location: 2 byte block: 10 3 \t(DW_OP_constu: 3)\n"

@testset "several declaration DIEs of one member: what any of them states stands" begin
    size = "    <1>   DW_AT_byte_size   : 4\n"
    decl = "    <1>   DW_AT_declaration : 1\n"
    for tag in ("class", "structure")
        full = _cs_unit("a", tag, size, _cs_member("a4", "f", "_ZN1K1fEv", CS_PUBLIC * CS_VIRTUAL) *
                                        _cs_member("a6", "g", "_ZN1K1gEv", ""))
        call = _cs_unit("b", tag, decl, _cs_member("b4", "f", "_ZN1K1fEv", "") *
                                        _cs_member("b6", "g", "_ZN1K1gEv", ""))
        for dump in (full * call, call * full)
            (_, _, _, _, abi) = _CS.parse_dwarf_dump(dump)
            rows = Dict(r["symbol"] => r for r in abi["K"]["methods"])
            @test rows["_ZN1K1fEv"]["accessibility"] == "public"
            @test rows["_ZN1K1fEv"]["virtual"] == true
            @test rows["_ZN1K1fEv"]["vtable_slot"] == 3
            # Stated nowhere: the default of the record's own kind.
            @test rows["_ZN1K1gEv"]["accessibility"] == (tag == "class" ? "private" : "public")
        end
    end
end
