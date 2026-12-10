#!/usr/bin/env julia
# test/test_member_static.jl — a member function beside a static member
# function of the same name (2026-12-10).
#
# `Text name()` and `static const char* name(Kind)` are, to Julia, a function
# of one argument each: the object for one, the enum for the other. Both were
# `name(::Any)`. Where both returned the same kind of thing the dedup kept one
# and the other was unreachable; where they did not (ROOT's
# `TDataType::GetTypeName()` returns a `TString`, its static twin a C string
# with a `_ptr` function beside it) both were written, and the final guard
# refused the whole wrapper: ROOT's Core, 190,000 lines, for one method.
#
# Two rules:
#   * `_integer_width_overloads`: a receiver beside a parameter makes that
#     parameter strict (its enum, its pointer's target), and the receiver stays
#     `::Any`, as it always has;
#   * `_dedup_method_chunks`: a chunk ANY of whose functions a later chunk
#     defines is dropped whole, not only one all of whose functions are.
#
# No toolchain: the prediction on synthetic rows, the dedup on synthetic
# chunks, then the C++ generator on synthetic metadata.
#
# Negative check: restore the old test in `_integer_width_overloads`
# (`any(m -> m[2][i] == "this", members) && continue`) and "a receiver beside
# a parameter" fails on its first line; make `_dedup_method_chunks` ask `all`
# again and "a chunk is dropped whole" fails.

using Test
using Libdl
using RepliBuild

const _MS_W = RepliBuild.Wrapper

function _ms_func(name, mangled, params; class = "ns::Field", ret = ("int", "Cint"), static = false)
    return Dict{String,Any}(
        "name" => name, "mangled" => mangled, "demangled" => "$class::$name",
        "class" => class, "is_method" => true, "is_vararg" => false, "is_noexcept" => false,
        "exported" => true, "has_object_pointer" => !static,
        "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j) for (n, c, j) in params],
        "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))
end

const _MS_THIS = ("this", "Field*", "Ptr{Field}")

@testset "a member function beside a static of the same name" begin
    bound = t -> t in ("Field", "Other")
    pred(fs) = _MS_W._integer_width_overloads(fs, Set{String}(), (jt, ct) -> String(jt);
                                              bound, is_enum = t -> t == "Kind")

    @testset "a receiver beside a parameter" begin
        m  = _ms_func("name", "_ZN2ns5Field4nameEv", [_MS_THIS])
        se = _ms_func("name", "_ZN2ns5Field4nameENS_4KindE", [("k", "Kind", "Kind")]; static = true)
        # the enum is strict, and the receiver is not: it stays `::Any`
        strict = pred(Any[m, se])
        @test strict == Dict("_ZN2ns5Field4nameENS_4KindE" => Set([1]))
        @test pred(Any[se, m]) == strict                                 # in either order
        # a pointer to another class this module emits
        sp = _ms_func("rank", "_ZN2ns5Field4rankEPKNS_5OtherE", [("o", "const Other*", "Ptr{Other}")]; static = true)
        mr = _ms_func("rank", "_ZN2ns5Field4rankEv", [_MS_THIS])
        @test pred(Any[mr, sp]) == Dict("_ZN2ns5Field4rankEPKNS_5OtherE" => Set([1]))
        # a second argument: only the first position is at stake
        m2 = _ms_func("scaled", "_ZN2ns5Field6scaledEi", [_MS_THIS, ("by", "int", "Cint")])
        s2 = _ms_func("scaled", "_ZN2ns5Field6scaledENS_4KindEi", [("k", "Kind", "Kind"), ("by", "int", "Cint")]; static = true)
        @test pred(Any[m2, s2]) == Dict("_ZN2ns5Field6scaledENS_4KindEi" => Set([1]))
        # two statics beside the member, an enum and another class: each its own
        @test pred(Any[mr, sp, _ms_func("rank", "_ZN2ns5Field4rankENS_4KindE", [("k", "Kind", "Kind")]; static = true)]) ==
              Dict("_ZN2ns5Field4rankEPKNS_5OtherE" => Set([1]), "_ZN2ns5Field4rankENS_4KindE" => Set([1]))
    end

    @testset "what is one signature to Julia stays one" begin
        m = _ms_func("twin", "_ZN2ns5Field4twinEv", [_MS_THIS])
        # a static taking a pointer to the class itself: what a receiver is
        same = _ms_func("twin", "_ZN2ns5Field4twinEPS0_", [("f", "Field*", "Ptr{Field}")]; static = true)
        @test isempty(pred(Any[m, same]))
        # a void*: `Any`, which tells it from nothing
        raw = _ms_func("twin", "_ZN2ns5Field4twinEPv", [("p", "void*", "Ptr{Cvoid}")]; static = true)
        @test isempty(pred(Any[m, raw]))
        # a pointer to a class nothing emits: `Any` too
        gone = _ms_func("twin", "_ZN2ns5Field4twinEPNS_4GoneE", [("g", "Gone*", "Ptr{Gone}")]; static = true)
        @test isempty(pred(Any[m, gone]))
    end

    @testset "every member's receiver is still never strict" begin
        # tinyxml2's two destructor entries, attributed to a base and a derived class
        d1 = _ms_func("~Field", "_ZN2ns5FieldD2Ev", [_MS_THIS])
        d2 = _ms_func("~Field", "_ZN2ns5OtherD2Ev", [("this", "Other*", "Ptr{Other}")])
        @test isempty(pred(Any[d1, d2]))
        # an overload set of members disagrees where it did, and not on `this`
        a = _ms_func("set", "_ZN2ns5Field3setEPKc", [_MS_THIS, ("s", "const char*", "Cstring")])
        b = _ms_func("set", "_ZN2ns5Field3setENS_4KindE", [_MS_THIS, ("k", "Kind", "Kind")])
        @test pred(Any[a, b]) == Dict("_ZN2ns5Field3setEPKc" => Set([2]), "_ZN2ns5Field3setENS_4KindE" => Set([2]))
    end

    @testset "a chunk is dropped whole when any of its functions is taken" begin
        chunk(sym, body) = "# Mangled symbol: `$sym`\n" * body
        member = chunk("_ZN2ns5Field4nameEv", "function ns_Field_name(this::Any)\n    1\nend\n")
        static = chunk("_ZN2ns5Field4nameENS_4KindE",
                       "function ns_Field_name(k::Any)::Union{String,Nothing}\n    2\nend\n\n" *
                       "function ns_Field_name_ptr(k::Any)::Cstring\n    3\nend\n")
        other = "function ns_other(x::Integer)\n    4\nend\n"
        sigs(cs) = reduce(vcat, [_MS_W._method_sig_keys(c) for c in cs]; init = String[])
        # the member last: it keeps `name`, and the static's pair goes whole
        kept = _MS_W._dedup_method_chunks([other, static, member])
        @test kept == [other, member]
        @test allunique(sigs(kept))
        # the static's pair last: it keeps both names, and the member goes
        kept = _MS_W._dedup_method_chunks([member, other, static])
        @test kept == [other, static]
        @test allunique(sigs(kept))
        # chunks that share nothing are all kept, as before
        @test _MS_W._dedup_method_chunks([other, member]) == [other, member]
    end

    @testset "the wrapper has both, and one method each" begin
        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "memberstatic"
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
        rec(name) = Dict{String,Any}("name" => name, "kind" => "struct", "byte_size" => "0x4",
                                     "members" => Any[Dict{String,Any}("name" => "v", "c_type" => "int", "julia_type" => "Cint",
                                                                       "offset" => "0x0", "size" => 4)])
        meta = Dict{String,Any}(
            "functions" => Any[
                _ms_func("name", "_ZN2ns5Field4nameEv", [_MS_THIS]; ret = ("int", "Cint")),
                _ms_func("name", "_ZN2ns5Field4nameENS_4KindE", [("k", "Kind", "Kind")]; static = true,
                         ret = ("const char*", "Cstring")),
                _ms_func("rank", "_ZN2ns5Field4rankEv", [_MS_THIS]),
                _ms_func("rank", "_ZN2ns5Field4rankEPKNS_5OtherE", [("o", "const Other*", "Ptr{Other}")]; static = true),
                _ms_func("twin", "_ZN2ns5Field4twinEv", [_MS_THIS]),
                _ms_func("twin", "_ZN2ns5Field4twinEPS0_", [("f", "Field*", "Ptr{Field}")]; static = true),
            ],
            "globals" => Dict{String,Any}(),
            "struct_definitions" => Dict{String,Any}(
                "Field" => rec("Field"), "Other" => rec("Other"),
                "__enum__Kind" => Dict{String,Any}("kind" => "enum", "underlying_type" => "unsigned int", "byte_size" => "0x4",
                                                   "enumerators" => Any[Dict{String,Any}("name" => "kA", "value" => 1),
                                                                        Dict{String,Any}("name" => "kB", "value" => 4)])),
            "record_abi" => Dict{String,Any}())
        code = _MS_W.generate_introspective_module_cpp(cfg, libref, meta, "MemberStatic",
                                                       _MS_W.create_type_registry(cfg), true)[1]
        heads(name) = sort!([String(m.captures[1]) for m in eachmatch(Regex("^function " * name * "\\(([^\\n]*)\\)", "m"), code)])
        # the member takes anything, as before; the static takes its enum
        @test length(heads("ns_Field_name")) == 2
        @test any(h -> startswith(h, "this::Any"), heads("ns_Field_name"))
        @test any(h -> startswith(h, "k::Kind"), heads("ns_Field_name"))
        # the static's `_ptr` function has the static's signature
        @test all(h -> startswith(h, "k::Kind"), heads("ns_Field_name_ptr")) && length(heads("ns_Field_name_ptr")) == 1
        @test length(heads("ns_Field_rank")) == 2
        @test any(h -> occursin("Ptr{Other}", h), heads("ns_Field_rank"))
        # one signature: one method
        @test length(heads("ns_Field_twin")) == 1
        # and nothing is defined twice, which is what refused ROOT's Core
        @test allunique(_MS_W._method_sig_keys(code))
        @test _MS_W._assert_no_duplicate_methods(code, "MemberStatic") === nothing
        ex = Meta.parseall(code)
        @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)
    end
end
