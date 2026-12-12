# =============================================================================
# Shorter calls the header has no default for (2026-12-11)
#
# A forced-unit row that leaves arguments out compiles when the header has
# defaults for them, and ALSO when another overload takes the shorter call
# through an implicit conversion: the Hub's Imath bound `half(FromBitsTag,
# unsigned short)` less one, which ran `half(float)`, and tinygltf
# `Value(const unsigned char*, size_t)` less one, which ran `Value(bool)`. A
# row is kept only when the unit's IR shows the call naming its member
# (Compiler._row_selects_its_member); a member row's call may be virtual, so
# the probe compile gives it a qualified twin on the same line
# (`replibuild_check::c<id>`), and two members sharing a prefix each have
# their row.
#
# Toolchain-free: the plans, the rows' lines with and without the twin, and
# the selection over hand-written IR. test_default_arg_overloads_live.jl
# builds test/default_overload_test and makes the calls.
# =============================================================================

using Test
using RepliBuild

const _DO = RepliBuild.Compiler

@testset "Shorter calls the header has no default for" begin
    hdr = ["/src/lib/include/lib.h"]
    def() = Dict{String,Any}("kind" => "class", "decl_files" => hdr)
    m(sym; virt = false) = Dict{String,Any}("symbol" => sym, "accessibility" => "public",
                                            "artificial" => false, "deleted" => false, "virtual" => virt)
    dm = Dict("_ZN3dov4CalcC4Eii" => "dov::Calc::Calc(int, int)",
              "_ZN3dov4CalcC4Eid" => "dov::Calc::Calc(int, double)",
              "_ZN3dov4CalcC4Ef" => "dov::Calc::Calc(float)",
              "_ZN3dov4CalcC4ENS0_4KindEi" => "dov::Calc::Calc(dov::Calc::Kind, int)",
              "_ZN3dov4Calc2shEii" => "dov::Calc::sh(int, int)",
              "_ZN3dov4Calc2shEid" => "dov::Calc::sh(int, double)",
              "_ZN3dov4Calc4vtagENS0_4KindEi" => "dov::Calc::vtag(dov::Calc::Kind, int)",
              "_ZN3dov4Calc4vtagEf" => "dov::Calc::vtag(float)")
    demangle = s -> get(dm, s, nothing)
    sd = Dict{String,Any}("Calc" => def())
    methods = [m("_ZN3dov4CalcC4Eii"), m("_ZN3dov4CalcC4Eid"), m("_ZN3dov4CalcC4Ef"), m("_ZN3dov4CalcC4ENS0_4KindEi"),
               m("_ZN3dov4Calc2shEii"), m("_ZN3dov4Calc2shEid"),
               m("_ZN3dov4Calc4vtagENS0_4KindEi"; virt = true), m("_ZN3dov4Calc4vtagEf"; virt = true)]
    ra = Dict{String,Any}("Calc" => Dict{String,Any}("methods" => methods, "constructors" => methods[1:4]))
    rows = _DO._default_argument_plan(sd, ra, Any[], String[]; demangle = demangle)["candidates"]
    onobj = [r for r in rows if get(r, "static", false) != true]
    by(sym, n; static = false) = only(r for r in rows if r["symbol"] == sym && length(r["parameters"]) == n &&
                                                       (get(r, "static", false) == true) == static)

    @testset "two members sharing a prefix each have the row" begin
        # Calc(int, int) and Calc(int, double) both leave (int): before, only
        # the first had the row, whichever member the call was.
        got = [(r["symbol"], r["parameters"]) for r in onobj if r["parameters"] == ["int"]]
        @test got == [("_ZN3dov4CalcC4Eii", ["int"]), ("_ZN3dov4CalcC4Eid", ["int"]),
                      ("_ZN3dov4Calc2shEii", ["int"]), ("_ZN3dov4Calc2shEid", ["int"])]
        # Calc(Kind, int) less one is a candidate; the IR is what drops it.
        @test by("_ZN3dov4CalcC4ENS0_4KindEi", 1)["parameters"] == ["dov::Calc::Kind"]
        # Within one member a prefix is still listed once.
        @test length(onobj) == length(unique((r["symbol"], r["parameters"]) for r in onobj))
        @test [r["id"] for r in rows] == collect(0:length(rows) - 1)
        # The heap plan likewise: one row per constructor for the shared (int).
        heap = _DO._heap_constructor_plan(sd, ra, Any[], String[]; demangle = demangle)["candidates"]
        @test [h["symbol"] for h in heap if h["parameters"] == ["int"]] == ["_ZN3dov4CalcC4Eii", "_ZN3dov4CalcC4Eid"]
        @test length(heap) == length(unique((h["symbol"], h["parameters"]) for h in heap))
    end

    @testset "a member row's qualified twin, in the probe only" begin
        v = by("_ZN3dov4Calc4vtagENS0_4KindEi", 1)
        plain = _DO._default_argument_line(v)
        probe = _DO._default_argument_line(v; probe = true)
        @test !occursin("replibuild_check", plain)
        id = v["id"]
        twin = " namespace replibuild_check { __attribute__((used)) static void c$(id)(dov::Calc* self, " *
               "replibuild_force::id<dov::Calc::Kind> a0) { (void)self->dov::Calc::vtag(" *
               "static_cast<replibuild_force::id<dov::Calc::Kind>&&>(a0)); } }"
        # The same line: the row, then its twin, then the row's comment.
        @test probe == replace(plain, "   // " => twin * "   // "; count = 1)
        @test !occursin('\n', probe)
        # A const member's twin takes a const object, as its row does.
        c = merge(by("_ZN3dov4Calc2shEid", 1), Dict{String,Any}("const" => true))
        @test occursin("static void c$(c["id"])(const dov::Calc* self, ", _DO._default_argument_line(c; probe = true))
        # A constructor's row and a static member's call their member
        # directly: no twin.
        for r in (by("_ZN3dov4CalcC4Eid", 1), by("_ZN3dov4Calc2shEid", 1; static = true))
            @test _DO._default_argument_line(r; probe = true) == _DO._default_argument_line(r)
        end
        # The unit: each row is still one line, traced to the same row.
        text = _DO._inline_ctor_unit_text(hdr, Any[], Any[], rows)
        ptext = _DO._inline_ctor_unit_text(hdr, Any[], Any[], rows; probe = true)
        @test _DO._unit_row_of_line(ptext) == _DO._unit_row_of_line(text)
        @test count('\n', ptext) == count('\n', text)
        @test occursin("replibuild_check", ptext) && !occursin("replibuild_check", text)
    end

    @testset "the call is the member's, as the IR names it" begin
        rid(sym, n; static = false) = by(sym, n; static = static)["id"]
        a = rid("_ZN3dov4CalcC4Eid", 1)              # Calc(int, double = 1) less 1: Calc(int, double)
        b = rid("_ZN3dov4CalcC4Eii", 1)              # Calc(int, int) less 1: compiles as Calc(int, double)
        k = rid("_ZN3dov4CalcC4ENS0_4KindEi", 1)     # Calc(Kind, int) less 1: compiles as Calc(float)
        t = rid("_ZN3dov4Calc4vtagENS0_4KindEi", 1)  # vtag(Kind, int) less 1: the twin calls vtag(float)
        s = rid("_ZN3dov4Calc2shEid", 1)             # sh(int, double = 2.5) less 1
        ss = rid("_ZN3dov4Calc2shEid", 1; static = true)
        ir = """
        define dso_local void @_ZN18replibuild_default$(length("d$a"))d$(a)EPN3dov4CalcEi(ptr %0, i32 %1) {
          call void @_ZN3dov4CalcC1Eid(ptr %0, i32 %1, double 1.0)
          ret void
        }
        define dso_local void @_ZN18replibuild_default$(length("d$b"))d$(b)EPN3dov4CalcEi(ptr %0, i32 %1) {
          call void @_ZN3dov4CalcC1Eid(ptr %0, i32 %1, double 1.0)
          ret void
        }
        define dso_local void @_ZN18replibuild_default$(length("d$k"))d$(k)EPN3dov4CalcENS0_4KindE(ptr %0, i32 %1) {
          %3 = uitofp i32 %1 to float
          call void @_ZN3dov4CalcC1Ef(ptr %0, float %3)
          ret void
        }
        define dso_local i32 @_ZN18replibuild_default$(length("d$t"))d$(t)EPN3dov4CalcENS0_4KindE(ptr %0, i32 %1) {
          %3 = load ptr, ptr %0
          %4 = load ptr, ptr %3
          %5 = call i32 %4(ptr %0, float 0.0)
          ret i32 %5
        }
        define internal void @_ZN16replibuild_checkL$(length("c$t"))c$(t)EPN3dov4CalcENS0_4KindE(ptr %0, i32 %1) {
          %3 = uitofp i32 %1 to float
          %4 = call i32 @_ZN3dov4Calc4vtagEf(ptr %0, float %3)
          ret void
        }
        define internal void @_ZN16replibuild_checkL$(length("c$s"))c$(s)EPN3dov4CalcEi(ptr %0, i32 %1) {
          %3 = call i32 @_ZN3dov4Calc2shEid(ptr %0, i32 %1, double 2.5)
          ret void
        }
        define dso_local i32 @_ZN18replibuild_default$(length("s$ss"))s$(ss)Ei(i32 %0) {
          ret i32 0
        }
        define dso_local ptr @_ZN14replibuild_new2n4Ei(i32 %0) {
          %2 = call ptr @_Znwm(i64 16)
          invoke void @_ZN3dov4CalcC2Eid(ptr %2, i32 %0, double 1.0) to label %3 unwind label %4
        3:
          ret ptr %2
        4:
          %5 = landingpad { ptr, i32 } cleanup
          call void @_ZdlPv(ptr %2)
          resume { ptr, i32 } %5
        }
        declare void @_ZN3dov4CalcC1Eid(ptr, i32, double)
        """
        path = tempname() * ".ll"
        write(path, ir)
        bodies = _DO._row_bodies(_DO._ir_symbol_graph(path)[1])
        rm(path; force = true)
        @test haskey(bodies, ('d', a)) && haskey(bodies, ('c', t)) && haskey(bodies, ('s', ss)) && haskey(bodies, ('n', 4))
        sel(sym, n; kw...) = _DO._row_selects_its_member(bodies, by(sym, n; kw...))
        @test sel("_ZN3dov4CalcC4Eid", 1)                    # its own constructor, as C1
        @test !sel("_ZN3dov4CalcC4Eii", 1)                   # the call is Calc(int, double)'s
        @test !sel("_ZN3dov4CalcC4ENS0_4KindEi", 1)          # the call is Calc(float)'s (Imath's half)
        @test !sel("_ZN3dov4Calc4vtagENS0_4KindEi", 1)       # the twin names vtag(float)
        @test sel("_ZN3dov4Calc2shEid", 1)                   # the twin names sh(int, double)
        @test !sel("_ZN3dov4Calc2shEid", 1; static = true)   # a static row's own body names no sh
        @test !sel("_ZN3dov4Calc2shEii", 1)                  # no body in the IR: not kept
        # A heap row, read through any constructor variant (here C2).
        h = Dict{String,Any}("id" => 4, "symbol" => "_ZN3dov4CalcC4Eid")
        @test _DO._row_selects_its_member(bodies, h; heap = true)
        @test !_DO._row_selects_its_member(bodies, merge(h, Dict{String,Any}("symbol" => "_ZN3dov4CalcC4Eii")); heap = true)
    end
end
