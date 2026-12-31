# `setproperties` on every record of a C wrapper, and what `propertynames` lists
# (2026-12-31; the Hub's capstone).
#
# - A C wrapper with one record that needs a setter (an anonymous member, bytes)
#   exported `setproperty` and `setproperties`, and both were a MethodError on
#   its plain structs and unions, which only `with` could change.
# - `op.type` reads the field `type_`, and `propertynames(op)` did not list it.
#
# Toolchain-free: both generators run on metadata written here and the modules
# are loaded in this process. The live twin is test_record_setters_live.jl.

using Test
using Libdl
using RepliBuild

const RSE_W = RepliBuild.Wrapper

rse_g(m, s) = Base.invokelatest(getfield, m, s)
rse_call(f, args...; kw...) = Base.invokelatest(f, args...; kw...)
rse_get(x, s) = Base.invokelatest(getproperty, x, s)
rse_names(x) = Base.invokelatest(propertynames, x)
rse_raised(f, args...; kw...) = try rse_call(f, args...; kw...); nothing catch e; sprint(showerror, e) end

rse_member(name, jt, ct, off, size; kw...) = Dict{String,Any}(
    "name" => name, "julia_type" => jt, "c_type" => ct, "offset" => "0x" * string(off; base = 16), "size" => size,
    (String(k) => v for (k, v) in kw)...)
rse_record(size, members...; kind = "struct", kw...) = Dict{String,Any}(
    "kind" => kind, "byte_size" => "0x" * string(size; base = 16), "members" => Any[members...],
    (String(k) => v for (k, v) in kw)...)

# struct Plain { int type; double w; };  union Num { int i; float f; };
# struct Op { int type; union { int reg; long long imm; int end; }; };
# packed struct Tight { char tag; int type; };
rse_int(n, off) = rse_member(n, "Cint", "int", off, 4)
function rse_metadata(; with_anonymous)
    sd = Dict{String,Any}(
        "Plain" => rse_record(16, rse_int("type", 0), rse_member("w", "Cdouble", "double", 8, 8)),
        "Num" => rse_record(4, rse_int("i", 0), rse_member("f", "Cfloat", "float", 0, 4); kind = "union"))
    with_anonymous && merge!(sd, Dict{String,Any}(
        "Tight" => rse_record(5, rse_member("tag", "Int8", "signed char", 0, 1), rse_int("type", 1)),
        "Op" => rse_record(16, rse_int("type", 0),
            rse_member("_anon1", "Op_anon1", "Op_anon1", 8, 8; anonymous_member = true)),
        "Op_anon1" => rse_record(8, rse_int("reg", 0), rse_member("imm", "Clonglong", "long long", 0, 8), rse_int("end", 0);
            kind = "union", anonymous = true)))
    recs = sort!(filter(k -> k != "Op_anon1", collect(keys(sd))))
    fn = Dict{String,Any}("name" => "take", "mangled" => "take", "demangled" => "take", "class" => "",
        "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true, "exported" => true,
        "parameters" => Any[Dict{String,Any}("name" => "p$i", "c_type" => "$r *", "julia_type" => "Ptr{$r}")
                            for (i, r) in enumerate(recs)],
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint", "size" => 4))
    return Dict{String,Any}("functions" => Any[fn], "globals" => Dict{String,Any}(), "struct_definitions" => sd,
                            "function_pointer_typedefs" => Dict{String,Any}())
end

function rse_module(lang, name; kw...)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "rse"
    root = "$(escape_string(dir))"
    [wrap]
    language = "$lang"
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    gen = lang == "c" ? RSE_W.generate_introspective_module_c : RSE_W.generate_introspective_module_cpp
    res = gen(cfg, libref, rse_metadata(; kw...), name, RSE_W.create_type_registry(cfg), true)
    code = res isa AbstractString ? String(res) : String(first(res))
    holder = Module(Symbol(name, "Holder"))
    Base.include_string(holder, code)
    return (code, rse_g(holder, Symbol(name)))
end

@testset "setproperties on every record" begin
    (code, M) = rse_module("c", "RseC"; with_anonymous = true)
    (with, set, sets) = (rse_g(M, s) for s in (:with, :setproperty, :setproperties))
    @test isempty(RSE_W._local_type_shadows(code))
    @test issubset((:setproperty, :setproperties), names(M))
    zero_(T) = rse_call(rse_g(M, T))

    @testset "$T.$n" for (T, n, v) in ((:Plain, :type, 7), (:Plain, :type_, 7), (:Plain, :w, 2),
                                       (:Op, :type, 7), (:Op, :imm, -5), (:Tight, :type, 7), (:Tight, :type_, 7))
        x = zero_(T)
        got = (rse_raised(set, x, n, v), rse_raised(sets, x; (n => v,)...))
        @test got == (nothing, nothing)
        got == (nothing, nothing) || continue
        @test rse_call(set, x, n, v) === rse_call(sets, x; (n => v,)...) === rse_call(with, x; (n => v,)...)
        @test rse_get(rse_call(set, x, n, v), n) == v
    end
    @testset "a union's bytes" begin
        u = rse_call(with, zero_(:Num); data = (5, 0, 0, 0))
        @test rse_raised(set, u, :data, (6, 0, 0, 0)) === nothing
        @test rse_get(rse_call(sets, u; data = (6, 0, 0, 0)), :data) == (6, 0, 0, 0)
        # It is mutable: assignment works, as it did.
        rse_call(setproperty!, u, :data, (0x07, 0x00, 0x00, 0x00))
        @test rse_get(u, :data) == (7, 0, 0, 0)
    end
    @testset "an unknown name: $T" for T in (:Plain, :Num, :Op, :Tight)
        x = zero_(T)
        w = rse_raised(with, x; nosuch = 1)
        @test w == (T in (:Plain, :Num) ? "ArgumentError: $(rse_g(M, T)) has no field nosuch" :
                    T === :Op ? "type $(rse_g(M, T)) has no settable field nosuch" : "type Tight has no settable field nosuch")
        @test rse_raised(set, x, :nosuch, 1) == rse_raised(sets, x; nosuch = 1) == w
    end
    # What does not convert is refused as `with` refuses it.
    @test rse_raised(set, zero_(:Plain), :type, 2^40) == rse_raised(with, zero_(:Plain); type = 2^40) != nothing
    @test occursin("setproperties", rse_raised(setproperty!, zero_(:Plain), :w, 1.0))

    # A library with no record that needs a setter keeps `with` alone.
    (plain, P) = rse_module("c", "RsePlain"; with_anonymous = false)
    @test !occursin("setpropert", replace(plain, r"\"\"\".*?\"\"\""s => "", ":setproperties" => "", "setproperties(s; kw...)" => "",
                                          "hasmethod(setproperty," => ""))
    @test !isdefined(P, :setproperty) && !isdefined(P, :setproperties)
    @test rse_get(rse_call(rse_g(P, :with), rse_call(rse_g(P, :Plain)); type = 7), :type) == 7
end

@testset "what propertynames lists: $lang" for lang in ("c", "cpp")
    (_, M) = rse_module(lang, lang == "c" ? "RseNamesC" : "RseNamesCpp"; with_anonymous = true)
    listed(T) = rse_names(rse_call(rse_g(M, T)))
    for T in (:Plain, :Op, :Tight)
        T_ = rse_g(M, T)
        ns = listed(T)
        # The fields first, as before; C's name once; and each can be read.
        @test ns[1:fieldcount(T_)] == fieldnames(T_)
        @test (T, :type in ns, allunique(ns)) == (T, true, true)
        @test all(n -> (rse_get(rse_call(T_), n); true), ns)
    end
    @test issubset((:type_, :type, :reg, :imm, :end), listed(:Op))
    # `end_` is the other name of an anonymous member's `end`, which is listed.
    @test !any(n -> startswith(String(n), "end_"), listed(:Op))
end

@testset "_listed_names" begin
    @test RSE_W._listed_names(["type" => "type_", "end__" => "end"], ["reg", "end"]) == ["type", "reg", "end"]
    @test RSE_W._listed_names(["type_" => "type"], ["type"], String[]) == String[]
    @test RSE_W._listed_names(Pair{String,String}[], String[]) == String[]
end
