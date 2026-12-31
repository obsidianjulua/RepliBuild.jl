#!/usr/bin/env julia
# test/test_record_index.jl — one index of the records per wrap
# (`TypeUtils.with_record_index`, 2026-12-31).
#
# Looking up a type the metadata does not have went over every record, for each
# function that met the type, and every function that took a class by value had
# the class classified again from nothing: three functions on a class of 6,000
# small records took 160 s to wrap. The index answers what the pass over the
# keys answered, and a record is classified once.
#
# The records here COUNT how often they are read, so the test needs no clock.
#
# Negative check: `with_record_index(f, structs) = f()`.

using Test
using RepliBuild

const _RI_T = RepliBuild.JLCSIRGenerator.TypeUtils
const _RI_F = RepliBuild.JLCSIRGenerator.FunctionGen

# A record table that counts passes over its keys and reads of its entries.
struct _RICounted <: AbstractDict{String,Any}
    d::Dict{String,Any}
    passes::Ref{Int}
    reads::Ref{Int}
end
_RICounted(d) = _RICounted(d, Ref(0), Ref(0))
Base.haskey(c::_RICounted, k) = haskey(c.d, k)
Base.getindex(c::_RICounted, k) = (c.reads[] += 1; c.d[k])
Base.get(c::_RICounted, k, default) = (c.reads[] += 1; get(c.d, k, default))
Base.length(c::_RICounted) = length(c.d)
Base.iterate(c::_RICounted, s...) = iterate(c.d, s...)
Base.keys(c::_RICounted) = (c.passes[] += 1; keys(c.d))

_ri_mem(n, t, off, size) = Dict{String,Any}("name" => n, "c_type" => t, "julia_type" => t, "offset" => off, "size" => size)
_ri_rec(size, ms...; kind = "struct", bases = Any[]) =
    Dict{String,Any}("kind" => kind, "byte_size" => size, "members" => Any[ms...], "base_classes" => Any[bases...])

# A vector class as swizzling ones are: a union of `n` small types, each with a
# base class. `drop` leaves the bases out of the table.
function _ri_vec(n; drop = false)
    s = Dict{String,Any}()
    s["Vec_xy"] = _ri_rec(16, _ri_mem("x", "float", 0, 4), _ri_mem("y", "float", 4, 4), _ri_mem("z", "double", 8, 8))
    members = Any[_ri_mem("xy", "Vec_xy", 0, 16)]
    for i in 1:n
        drop || (s["Base<$i>"] = _ri_rec(1, _ri_mem("b", "char[1]", 0, 1)))
        s["Part<$i>"] = _ri_rec(1; bases = [Dict{String,Any}("type" => "Base<$i>", "offset" => 0)])
        push!(members, _ri_mem("p$i", "Part<$i>", 0, 1))
    end
    s["Vec"] = _ri_rec(16, members...; kind = "union")
    return s
end

@testset "record index: the answers of the pass over the keys" begin
    keysets = [
        ["Box<int>>>", "Box<int> > >", "Box<int>  >", "Box<int>> >", "Box<int> >>"],
        ["A", "A >", "B<C<int> >", "B<C<int> > >", "C<int>", "__enum__E", "ns::E", "Z<Y<X> > >"],
    ]
    asked = 0
    for ks in keysets, order in (ks, reverse(ks))
        d = Dict{String,Any}(k => Dict{String,Any}() for k in order)
        for q in unique(vcat(ks, rstrip.(ks, Ref([' ', '>'])), ks .* ">", ks .* " >", ["Box<int>", "nope", "", ">", "A>>"]))
            q = String(q)
            plain = _RI_T._fuzzy_struct_lookup(q, d)
            @test (q, _RI_T.with_record_index(() -> _RI_T._fuzzy_struct_lookup(q, d), d)) == (q, plain)
            @test (q, RepliBuild.Wrapper._fuzzy_dwarf_lookup(SubString(q), d)) == (q, plain)
            asked += 1
        end
    end
    @test asked > 40
    # Several matches: the smallest key.
    d = Dict{String,Any}(k => 1 for k in keysets[1])
    @test _RI_T.with_record_index(() -> _RI_T._fuzzy_struct_lookup("Box<int>", d), d) == minimum(keysets[1])
end

@testset "record index: it answers for its own table only, and ends with its scope" begin
    a = Dict{String,Any}("Box<int>> >" => 1)
    b = Dict{String,Any}("Box<int> >>" => 1)
    _RI_T.with_record_index(a) do
        @test _RI_T._fuzzy_struct_lookup("Box<int>", b) == "Box<int> >>"
        @test _RI_T._fuzzy_struct_lookup("Box<int>", a) == "Box<int>> >"
        _RI_T.with_record_index(b) do
            @test _RI_T._fuzzy_struct_lookup("Box<int>", a) == "Box<int>> >"
        end
    end
    a["Box<int>  >"] = 1                       # changed after the scope: seen
    @test _RI_T._fuzzy_struct_lookup("Box<int>", a) == "Box<int>  >"
    @test _RI_T._RECORD_INDEX[] === nothing
    @test _RI_T.with_record_index(() -> 7, nothing) == 7       # metadata with no records
end

@testset "record index: a class is walked once, and a miss is no pass over the keys" begin
    n = 200
    f(i) = Dict{String,Any}("mangled" => "f$i", "parameters" => Any[Dict{String,Any}("c_type" => "Vec"), Dict{String,Any}("c_type" => "Vec")],
                            "return_type" => Dict{String,Any}("c_type" => "Vec"))
    for drop in (false, true)
        c = _RICounted(_ri_vec(n; drop))
        ask(k) = [_RI_F.thunk_crossings(f(i), c, Dict{String,Any}(); abi = :sysv) for i in 1:k]
        plain = ask(1)
        (unindexed_passes, unindexed_reads) = (c.passes[], c.reads[])
        c.passes[] = c.reads[] = 0
        (one, reads_one, more) = _RI_T.with_record_index(c) do
            one = ask(1)
            reads_one = c.reads[]
            (one, reads_one, ask(20))
        end
        @test repr(one) == repr(plain)
        @test all(x -> repr(x) == repr(plain[1]), more)
        @test (one[1].trap === nothing) == !drop
        @test c.passes[] == 1                                      # building the index
        @test reads_one < 20 * length(c)                           # linear in the records
        @test c.reads[] - reads_one < 20 * 10                      # ...and not paid again per function
        @test !drop || unindexed_passes > n                        # what it replaced
        @test unindexed_reads > 2 * reads_one
    end
end

@testset "record index: every classifier answers as it does without one" begin
    same = Dict{String,Any}(     # `graph : graph`, as a name two types share
        "graph" => merge(_ri_rec(8, _ri_mem("p", "int", 0, 4); bases = [Dict{String,Any}("type" => "graph", "offset" => 0)]),
                         Dict{String,Any}("alignment" => 8)),
        "user"  => merge(_ri_rec(16, _ri_mem("g", "graph", 0, 8), _ri_mem("d", "double", 8, 8)), Dict{String,Any}("alignment" => 8)))
    checked = 0
    for d in (_ri_vec(3), _ri_vec(3; drop = true), same), key in sort!(collect(keys(d)))
        qs = [() -> _RI_F.sysv_record_abi(key, d), () -> _RI_F.sysv_record_abi(key, d; vectors = false),
              () -> _RI_F._sysv_record_align(key, d), () -> _RI_F._sysv_record_align(key, d; own = false),
              () -> _RI_F.holds_vector(key, d), () -> _RI_F.conflicted_within(key, d), () -> _RI_F._table_entry(key, d)]
        d === same && deleteat!(qs, 4)         # with no alignment of its own the walk has no end, index or not
        for (i, q) in enumerate(qs)
            want = repr(q())
            # Asked first by every other record of the table, then twice.
            got = _RI_T.with_record_index(d) do
                for k in keys(d); _RI_F.sysv_record_abi(k, d); _RI_F.conflicted_within(k, d); _RI_F.holds_vector(k, d); end
                (repr(q()), repr(q()))
            end
            @test (key, i, got) == (key, i, (want, want))
            checked += 1
        end
    end
    @test checked > 60
end
