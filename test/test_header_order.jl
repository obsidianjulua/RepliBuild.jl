# =============================================================================
# The include block of a generated unit (2026-12-31)
#
# A generated unit includes the library's headers, and a header can be right
# only after another one. `Compiler._settle_include_block` makes a block that
# compiles and leaves out the fewest headers; it never judges one by whether it
# compiles by itself. A kind of row new to a unit puts the headers only it
# brings in a later group, which costs the earlier ones nothing.
#
# The compiler here is a model: which names a header needs and gives. The
# build with clang is test_header_order_live.jl's.
# =============================================================================

using Test
using RepliBuild

const _HO = RepliBuild.Compiler

# A header: what it includes, needs, gives, and must not follow; `open` leaves
# a scope open, which only `close` ends.
_ho(; includes = String[], needs = String[], gives = String[], clashes = String[], open = false, close = false) =
    (; includes, needs, gives, clashes, open, close)

# `compiles(headers, tag)` over the model, counting its calls.
function _ho_compiler(model)
    calls = Ref(0)
    lk = ReentrantLock()
    function compiles(hs, tag)
        lock(() -> calls[] += 1, lk)
        (seen, given, depth, err) = (Set{String}(), Set{String}(), 0, nothing)
        function take(h)
            (h in seen || err !== nothing) && return
            push!(seen, h)
            m = model[h]
            foreach(take, m.includes)
            err === nothing || return
            for n in m.needs
                n in given || (err = "$h: error: no $n"; return)
            end
            any(in(given), m.clashes) && (err = "$h: error: clash"; return)
            m.close && depth == 0 && (err = "$h: error: extraneous brace"; return)
            depth += m.open - m.close
            union!(given, m.gives)
        end
        foreach(take, hs)
        err === nothing && depth > 0 && (err = "$(last(hs)): error: expected brace")
        return err
    end
    return (compiles, calls)
end

@testset "The include block of a generated unit" begin
    concurrencpp = Dict(
        "err.h" => _ho(needs = ["API"]), "exec.h" => _ho(gives = ["API"]),
        "lock.h" => _ho(gives = ["API"]), "res.h" => _ho(includes = ["err.h"]))

    @testset "a block that compiles is the block as planned" begin
        (compiles, calls) = _ho_compiler(concurrencpp)
        u = _HO._UnitBlock(compiles)
        planned = ["exec.h", "lock.h", "res.h"]
        @test isempty(_HO._settle_block!(u, planned, () -> error("not asked")))
        @test _HO._unit_block!(u, planned) == planned
        @test calls[] == 1
    end

    @testset "a header right only after another goes behind it" begin
        (compiles, _) = _ho_compiler(concurrencpp)
        (block, bad) = _HO._settle_include_block(compiles, [["err.h", "exec.h", "lock.h", "res.h"]])
        @test isempty(bad)
        # res.h fails alone too, and is right in its place.
        @test block == ["exec.h", "lock.h", "res.h", "err.h"]
        # As the forced unit groups them: err.h is what the destructor rows bring.
        (block, bad) = _HO._settle_include_block(compiles, [String[], ["exec.h", "res.h"], ["err.h"], ["lock.h"]])
        @test (block, isempty(bad)) == (["exec.h", "res.h", "err.h", "lock.h"], true)
    end

    @testset "only what compiles nowhere is left out" begin
        model = merge(concurrencpp, Dict(
            "begin.h" => _ho(open = true), "clash.h" => _ho(clashes = ["API"]), "never.h" => _ho(needs = ["NOTHING"]),
            "uses_never.h" => _ho(includes = ["never.h"])))
        (compiles, _) = _ho_compiler(model)
        (block, bad) = _HO._settle_include_block(compiles, [sort!(collect(keys(model)))])
        # clash.h compiles by itself, and first: exec.h is not blamed for it.
        @test sort!(collect(keys(bad))) == ["begin.h", "never.h", "uses_never.h"]
        @test bad["never.h"] == "never.h: error: no NOTHING"
        @test compiles(block, "") === nothing
        @test sort(block) == ["clash.h", "err.h", "exec.h", "lock.h", "res.h"]
        # Two that compile apart and not together: the later one leaves.
        model = Dict("a.h" => _ho(gives = ["max"]), "b.h" => _ho(), "c.h" => _ho(clashes = ["max"]), "d.h" => _ho())
        (block, bad) = _HO._settle_include_block(first(_ho_compiler(model)), [["a.h", "b.h", "c.h", "d.h"]])
        @test (block, collect(keys(bad))) == (["a.h", "b.h", "d.h"], ["c.h"])
    end

    @testset "a later group costs an earlier one nothing" begin
        model = Dict("a.h" => _ho(), "b.h" => _ho(clashes = ["NEW"]), "new.h" => _ho(gives = ["NEW"]),
                     "0.h" => _ho(open = true), "lacks.h" => _ho(needs = ["NEW"]))
        (compiles, _) = _ho_compiler(model)
        (block, bad) = _HO._settle_include_block(compiles, [["a.h", "b.h", "lacks.h"], ["0.h", "new.h"]])
        # ...and may bring what one of them lacked.
        @test (block, collect(keys(bad))) == (["a.h", "b.h", "new.h", "lacks.h"], ["0.h"])
    end

    @testset "many headers take few compiles in a row" begin
        model = Dict("h$(lpad(i, 3, '0')).h" => _ho() for i in 1:200)
        model["h050.h"] = _ho(open = true)
        model["h120.h"] = _ho(needs = ["LATE"])
        model["h190.h"] = _ho(gives = ["LATE"])
        hs = sort!(collect(keys(model)))
        (compiles, calls) = _ho_compiler(model)
        (block, bad) = _HO._settle_include_block(compiles, [hs])
        @test collect(keys(bad)) == ["h050.h"]
        @test block == vcat(filter(!in(("h050.h", "h120.h")), hs), ["h120.h"])
        @test calls[] < 2 * length(hs)
        # Prefixes alone, as where every header compiles by itself.
        (compiles, calls) = _ho_compiler(model)
        block = String[]
        @test _HO._append_headers!(block, hs, compiles, "t") == ["h050.h", "h120.h"]
        @test calls[] < 60
    end

    @testset "a row that leaves takes no header another one needs" begin
        (compiles, calls) = _ho_compiler(concurrencpp)
        u = _HO._UnitBlock(compiles)
        all = ["err.h", "exec.h", "lock.h", "res.h"]
        @test isempty(_HO._settle_block!(u, all, () -> [all]))
        @test _HO._unit_block!(u, all) == ["exec.h", "lock.h", "res.h", "err.h"]
        # One provider of the macro is enough...
        @test _HO._unit_block!(u, ["err.h", "lock.h"]) == ["lock.h", "err.h"]
        # ...and without any the last block that compiled stays, asked once.
        @test _HO._unit_block!(u, ["err.h"]) == ["lock.h", "err.h"]
        n = calls[]
        @test _HO._unit_block!(u, ["err.h"]) == ["lock.h", "err.h"]
        @test calls[] == n
    end

    @testset "the wrap names the header and the classes" begin
        G = RepliBuild.Wrapper
        reason = _HO._left_out_reason("/lib/include/stray.h", "/lib/include/stray.h:4:1: error: unknown type name 'X'")
        said(f) = (p = tempname(); open(io -> redirect_stdout(f, io), p, "w"); read(p, String))
        out = said() do
            G._report_inline_constructors(Dict("forced" => Any[], "skipped" => Any[
                Dict("class" => "Stray", "symbol" => "_ZN5StrayC4Ei", "reason" => reason)]))
            G._report_unasked_classes(Dict("skipped" => Any[
                Dict("class" => "Stray", "symbol" => "", "reason" => reason, "unasked" => true),
                Dict("class" => "Judged", "symbol" => "", "reason" => "does not compile: x")]))
        end
        @test occursin(r"with an inline constructor left undefined, [^\n]*\(stray\.h; [^\n]*: Stray\n", out)
        @test occursin(r"no `Managed<X>\(args\.\.\.\)`, its header does not compile[^\n]*stray\.h[^\n]*: Stray\n", out)
        @test !occursin("Judged", out)
    end
end
