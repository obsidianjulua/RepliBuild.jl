#!/usr/bin/env julia
# test/test_const_twins.jl — of a const member function and its twin that is
# not const, the wrapper calls the twin (2026-12-07).
#
# `T& at(int)` and `const T& at(int) const` are one Julia signature, and the
# dedup kept whichever came last: always the const one, since the metadata
# follows nm's sorted demangled listing. C++ calls the other on an object that
# is not const, which is every object a Julia caller holds, and where the two
# do different things it mattered: jsoncpp's `Value::operator[](key)` adds a
# missing member and its const twin hands back the library's one shared null
# value, so `root["key"]` from Julia never added a member, and a write through
# the result changed what every later missing key read.
#
# `Wrapper._const_shadowed` names the const twins that are not emitted. The
# const one stays where it is the one that gives Julia a value (another return
# type; text or a vector read from a `const&`), where the twin is not emitted,
# and where a `[wrap.rename]` key gave it a name of its own.
#
# No toolchain: the rule on synthetic rows, then the C++ generator on
# synthetic metadata.
#
# Negative check: make `_const_shadowed` return an empty set and "the wrapper
# calls the twin that is not const" fails (the const thunks are the ones
# named), as does "the rule" on its first line.

using Test
using Libdl
using RepliBuild

const _CT_W = RepliBuild.Wrapper

function _ct_func(name, mangled, params; class = "ns::Table", ret = ("void", "Cvoid"), default = nothing)
    f = Dict{String,Any}(
        "name" => name, "mangled" => mangled, "demangled" => "$class::$name",
        "class" => class, "is_method" => true, "is_vararg" => false, "is_noexcept" => false,
        "exported" => true, "has_object_pointer" => true,
        "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j) for (n, c, j) in params],
        "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))
    default === nothing || (f["default_arguments"] = Dict{String,Any}("of" => default[1], "omitted" => default[2]))
    return f
end

const _CT_THIS = ("this", "Table*", "Ptr{Table}")
const _CT_CTHIS = ("this", "const Table*", "Ptr{Table}")
const _CT_KEY = ("key", "int", "Cint")
const _CT_REF = ("Cell&", "Ref{Cell}")
const _CT_CREF = ("const Cell&", "Ref{Cell}")

@testset "const and non-const member pairs" begin
    S = (fs; reads = _ -> false, kw...) -> _CT_W._const_shadowed(fs, reads; kw...)

    @testset "the rule" begin
        at  = _ct_func("at", "_ZN2ns5Table2atEi", [_CT_THIS, _CT_KEY]; ret = _CT_REF)
        atc = _ct_func("at", "_ZNK2ns5Table2atEi", [_CT_CTHIS, _CT_KEY]; ret = _CT_CREF)
        # a pair that differs only in the constness of what it hands back
        @test S(Any[at, atc]) == Set(["_ZNK2ns5Table2atEi"])
        # ...in either order of the rows
        @test S(Any[atc, at]) == Set(["_ZNK2ns5Table2atEi"])
        # a pair that returns the same thing
        n  = _ct_func("n", "_ZN2ns5Table1nEv", [_CT_THIS]; ret = ("int", "Cint"))
        nc = _ct_func("n", "_ZNK2ns5Table1nEv", [_CT_CTHIS]; ret = ("int", "Cint"))
        @test S(Any[n, nc]) == Set(["_ZNK2ns5Table1nEv"])
        # a const member with no twin is emitted
        @test isempty(S(Any[atc]))
        @test isempty(S(Any[atc, n]))
        # a twin that is not const and has no const one changes nothing
        @test isempty(S(Any[at, n]))
        # a pointer return, and a `const` written after the type
        p  = _ct_func("first", "_ZN2ns5Table5firstEv", [_CT_THIS]; ret = ("Cell*", "Ptr{Cell}"))
        pc = _ct_func("first", "_ZNK2ns5Table5firstEv", [_CT_CTHIS]; ret = ("Cell const*", "Ptr{Cell}"))
        @test S(Any[p, pc]) == Set(["_ZNK2ns5Table5firstEv"])
    end

    @testset "the const one stays where it gives the value" begin
        # a value beside its address: `long peek(int) const`, `long& peek(int)`
        v  = _ct_func("peek", "_ZN2ns5Table4peekEi", [_CT_THIS, _CT_KEY]; ret = ("long&", "Ref{Clong}"))
        vc = _ct_func("peek", "_ZNK2ns5Table4peekEi", [_CT_CTHIS, _CT_KEY]; ret = ("long", "Clong"))
        @test isempty(S(Any[v, vc]))
        # a record by value beside a reference: an object either way, so the twin C++ calls
        r  = _ct_func("cell", "_ZN2ns5Table4cellEi", [_CT_THIS, _CT_KEY]; ret = _CT_REF)
        rc = _ct_func("cell", "_ZNK2ns5Table4cellEi", [_CT_CTHIS, _CT_KEY]; ret = ("Cell", "Cell"))
        @test S(Any[r, rc]) == Set(["_ZNK2ns5Table4cellEi"])
        # text the wrapper reads from a `const&`, where the twin's reference is an address
        t  = _ct_func("title", "_ZN2ns5Table5titleEv", [_CT_THIS]; ret = ("Str&", "Ref{Str}"))
        tc = _ct_func("title", "_ZNK2ns5Table5titleEv", [_CT_CTHIS]; ret = ("const Str&", "Ref{Str}"))
        reads = c -> startswith(strip(c), "const ")
        @test isempty(S(Any[t, tc]; reads = reads))
        @test S(Any[t, tc]) == Set(["_ZNK2ns5Table5titleEv"])       # ...and without that reading it is a plain pair
        # both read the same way (a string returned by value from both): a plain pair
        sv  = _ct_func("name", "_ZN2ns5Table4nameEv", [_CT_THIS]; ret = ("Str", "Str"))
        svc = _ct_func("name", "_ZNK2ns5Table4nameEv", [_CT_CTHIS]; ret = ("Str", "Str"))
        @test S(Any[sv, svc]; reads = _ -> true) == Set(["_ZNK2ns5Table4nameEv"])
    end

    @testset "the const one stays where the twin is not emitted, or has another name" begin
        at  = _ct_func("at", "_ZN2ns5Table2atEi", [_CT_THIS, _CT_KEY]; ret = _CT_REF)
        atc = _ct_func("at", "_ZNK2ns5Table2atEi", [_CT_CTHIS, _CT_KEY]; ret = _CT_CREF)
        @test isempty(S(Any[at, atc]; emitted = m -> m != "_ZN2ns5Table2atEi"))
        # a [wrap.rename] key on the const twin's symbol gives it its own name: both are emitted
        (got, _) = _CT_W.with_renames(Dict("_ZNK2ns5Table2atEi" => "ns_Table_at_const")) do
            S(Any[at, atc])
        end
        @test isempty(got)
        # ...and a key that renames both alike changes nothing
        (got, _) = _CT_W.with_renames(Dict("ns_Table_at" => "table_at")) do
            S(Any[at, atc])
        end
        @test got == Set(["_ZNK2ns5Table2atEi"])
    end

    @testset "default-argument entry points follow their member" begin
        g   = _ct_func("grow", "_ZN2ns5Table4growEil", [_CT_THIS, _CT_KEY, ("start", "long", "Clong")]; ret = _CT_REF)
        gc  = _ct_func("grow", "_ZNK2ns5Table4growEil", [_CT_CTHIS, _CT_KEY, ("start", "long", "Clong")]; ret = _CT_CREF)
        d   = _ct_func("grow", "_ZN18replibuild_default2d1EPN2ns5TableEi", [_CT_THIS, _CT_KEY];
                       ret = _CT_REF, default = ("_ZN2ns5Table4growEil", 1))
        dc  = _ct_func("grow", "_ZN18replibuild_default2d0EPKN2ns5TableEi", [_CT_CTHIS, _CT_KEY];
                       ret = _CT_CREF, default = ("_ZNK2ns5Table4growEil", 1))
        @test S(Any[g, gc, d, dc]) == Set(["_ZNK2ns5Table4growEil", "_ZN18replibuild_default2d0EPKN2ns5TableEi"])
        # the const member's short call with no short call of the twin beside it stays
        @test S(Any[g, gc, dc]) == Set(["_ZNK2ns5Table4growEil"])
        # ...and one that leaves another number of arguments out is no twin
        d2 = _ct_func("grow", "_ZN18replibuild_default2d2EPN2ns5TableE", [_CT_THIS];
                      ret = _CT_REF, default = ("_ZN2ns5Table4growEil", 2))
        @test S(Any[g, gc, d2, dc]) == Set(["_ZNK2ns5Table4growEil"])
    end

    @testset "the wrapper calls the twin that is not const" begin
        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "consttwins"
        root = "$(escape_string(dir))"
        [wrap]
        language = "cpp"
        [types]
        strictness = "warn"
        allow_unknown_structs = true
        [cache]
        enabled = false
        """)
        cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
        libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
        rec(name, members) = Dict{String,Any}(
            "name" => name, "kind" => "struct", "byte_size" => string("0x", string(8 * length(members), base = 16)),
            "members" => Any[Dict{String,Any}("name" => m, "c_type" => "long", "julia_type" => "Clong",
                                              "offset" => string("0x", string(8 * (i - 1), base = 16)), "size" => 8)
                             for (i, m) in enumerate(members)])
        meta = Dict{String,Any}(
            "functions" => Any[
                _ct_func("at", "_ZN2ns5Table2atEi", [_CT_THIS, _CT_KEY]; ret = ("Cell&", "Ptr{Cell}")),
                _ct_func("at", "_ZNK2ns5Table2atEi", [_CT_CTHIS, _CT_KEY]; ret = ("const Cell&", "Ptr{Cell}")),
                _ct_func("peek", "_ZN2ns5Table4peekEi", [_CT_THIS, _CT_KEY]; ret = ("long&", "Ptr{Clong}")),
                _ct_func("peek", "_ZNK2ns5Table4peekEi", [_CT_CTHIS, _CT_KEY]; ret = ("long", "Clong")),
                _ct_func("count", "_ZNK2ns5Table5countEv", [_CT_CTHIS]; ret = ("int", "Cint")),
            ],
            "globals" => Dict{String,Any}(),
            "struct_definitions" => Dict{String,Any}("Cell" => rec("Cell", ["value"]), "Table" => rec("Table", ["a", "b"])),
            "record_abi" => Dict{String,Any}())
        res = _CT_W.generate_introspective_module_cpp(cfg, libref, meta, "ConstTwins",
                                                      _CT_W.create_type_registry(cfg), true)
        code = res[1]
        needed = res[2]
        thunks(name) = begin
            out = String[]
            for m in eachmatch(Regex("^function ns_Table_" * name * "\\([^\\n]*\\n(.*?)^end", "ms"), code)
                append!(out, String[String(t.captures[1]) for t in eachmatch(r"_mlir_ciface_(\w+?)_thunk", m.captures[1])])
            end
            out
        end
        @test thunks("at") == ["_ZN2ns5Table2atEi"]                 # one method, and it is the twin's
        @test thunks("peek") == ["_ZNK2ns5Table4peekEi"]            # the value, as before
        @test thunks("count") == ["_ZNK2ns5Table5countEv"]
        @test !occursin("_ZNK2ns5Table2atEi", code)
        # The thunk set is what the text calls: the const twin leaves no thunk behind.
        @test "_ZN2ns5Table2atEi" in needed
        @test !("_ZNK2ns5Table2atEi" in needed)
        @test "_ZNK2ns5Table4peekEi" in needed
    end
end
