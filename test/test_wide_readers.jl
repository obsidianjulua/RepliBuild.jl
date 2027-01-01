# =============================================================================
# A record whose members have more types than one function may return, with no
# compiler (2026-12-31)
#
# From the 128th plain-data return type on, Julia gives a caller another type's
# value or ends the process, so a `getproperty` over a thousand members read one
# member as another (the Hub's glm with its swizzles). `_split_wide_readers`
# writes such a record's reader as one method per name, in both generators, and
# `_assert_no_wide_readers` refuses a wrapper that still holds such a function.
#
# No text here is run in the wide form it had: that is what ends the process.
# test_wide_readers_live.jl reads a library's records.
# =============================================================================

using Test
using RepliBuild
using Libdl

const _WR_W = RepliBuild.Wrapper

_wr_split(text) = redirect_stdout(() -> _WR_W._split_wide_readers(text), devnull)
_wr_types(n) = join("struct T$k\n    tag::UInt8\nend\n" for k in 1:n)
_wr_load(text) = (m = Module(:WRProbe); Core.eval(m, :(using Base)); Base.include_string(m, text); m)

# The forms the emitters write: a byte blob's branches and a struct of fields'.
_wr_blob(n; type = k -> "T$k") = """
struct B
    _data::NTuple{$n, UInt8}
end
function Base.getproperty(x::B, s::Symbol)
    s === :_data && return getfield(x, :_data)
    s === :other && (s = :m2)
$(join(("    if s === :m$k\n        buf = Ref(getfield(x, :_data))\n" *
        "        return GC.@preserve buf unsafe_load(Ptr{$(type(k))}(pointer_from_objref(buf) + $(k - 1)))\n    end" for k in 1:n), "\n"))
    Base.error("type B has no field \$s")
end
"""
_wr_fields(n; getter = "") = "struct F\n" * join("    m$k::T$k\n" for k in 1:n) * "end\n" * getter

function _wr_refusal(text)
    try
        _WR_W._assert_no_wide_readers(text, "Probe")
        return ""
    catch e
        return sprint(showerror, e)
    end
end

# Every member, by a name computed at run time in a compiled function.
_wr_read(v, s) = getproperty(v, s)
_wr_wrong(m, v, n) = [k for k in 1:n if _wr_read(v, Symbol("m", k)) !== getfield(m, Symbol("T", k))(k)]

function _wr_read_blob(m, n)
    v = m.B(ntuple(k -> UInt8(k), n))
    @test isempty(_wr_wrong(m, v, n))
    @test v.other === m.T2(2)                                # the member's second name
    @test v._data === ntuple(k -> UInt8(k), n)
    @test_throws ErrorException v.nothing_here
    @test Base.infer_return_type(x -> x.m130, (m.B,)) === m.T130
    @test Base.infer_return_type(_wr_read, (m.B, Symbol)) === Any
    w = m.setproperty(m.setproperty(m.setproperty(v, :m130, m.T130(0xff)), :other, m.T2(0xfe)), :first_tag, 0xfd)
    @test _wr_wrong(m, w, n) == [1, 2, 130]
    @test (w.m1, w.m2, w.m130) === (m.T1(0xfd), m.T2(0xfe), m.T130(0xff))
    @test_throws ErrorException m.setproperty(v, :nothing_here, 1)
    @test Base.infer_return_type(m.setproperty, (m.B, Symbol, Int)) === m.B
end

function _wr_read_fields(m, n, injected)
    bytes = UInt8[k for k in 1:n]
    v = GC.@preserve bytes unsafe_load(Ptr{m.F}(pointer(bytes)))
    @test isempty(_wr_wrong(m, v, n))
    @test Base.infer_return_type(_wr_read, (m.F, Symbol)) === Any
    @test Base.infer_return_type(x -> x.m130, (m.F,)) === m.T130
    injected && @test v.inner === 0x03
    w = m._rb_setfield_copy(v, :m130, m.T130(0xff))
    @test _wr_wrong(m, w, n) == [130]
    @test w.m130 === m.T130(0xff)
    @test_throws ErrorException m._rb_setfield_copy(v, :nothing_here, 1)
    @test_throws ErrorException v.nothing_here
end

@testset "A record with more member types than a function may return" begin
    limit = _WR_W.MAX_READER_TYPES
    @test 2limit < 127                          # two records' members in one caller

    @testset "at the limit nothing moves" begin
        # `_data` is a type of its own.
        at = _wr_types(limit) * _wr_blob(limit - 1)
        @test _wr_split(at) === at
        @test _wr_refusal(at) == ""
        over = _wr_types(limit) * _wr_blob(limit)
        @test _wr_split(over) != over
        @test occursin("getproperty(x::B, s::Symbol)", _wr_refusal(over))
        fields = _wr_types(limit) * _wr_fields(limit)
        @test _wr_split(fields) === fields
        # Many members of a few types are one function as before.
        few = _wr_types(4) * _wr_blob(300; type = k -> "T$(mod1(k, 4))")
        @test _wr_split(few) === few
        @test _wr_refusal(few) == ""
    end

    # Unsplit, reading one of these records is what ends the process, so each is
    # read only where it was split.
    n = 140                                          # past Julia's 127
    @testset "a record held as bytes" begin
        setter = _WR_W._blob_setter_chunk("B", [_WR_W._blob_store_expr("m$k", k - 1, :typed_struct; struct_name = "T$k") for k in 1:n],
            ["    if s === :first_tag\n        return setproperty(x, :m1, T1(v))\n    end"]; respelled = ["other" => "m2"])
        text = _wr_split(_wr_types(n) * _wr_blob(n) * setter)
        @test _wr_refusal(text) == ""
        @test _WR_W._assert_no_duplicate_methods(text, "Probe") === nothing
        split_ = occursin("Base.getproperty(x::B, s::Symbol) = _rb_member(x, Base.Val(s))", text) &&
                 occursin("function setproperty(x::B, s::Symbol, v)::B\n    return _rb_set_member(x, Base.Val(s), v)\nend", text)
        @test split_
        split_ && Base.invokelatest(_wr_read_blob, _wr_load(text), n)
    end

    @testset "a struct of fields" begin
        inject = "function Base.getproperty(x::F, s::Symbol)\n    s === :inner && return getfield(getfield(x, :m3), :tag)\n" *
                 "    return getfield(x, s)\nend\n"
        for getter in ("", inject)
            text = _wr_split(_wr_types(n) * _wr_fields(n; getter) * _WR_W._field_setter_helpers_chunk())
            @test _wr_refusal(text) == ""
            split_ = occursin("_rb_member(x, Base.Val(s))", text)
            @test split_
            split_ && Base.invokelatest(_wr_read_fields, _wr_load(text), n, !isempty(getter))
        end
    end

    @testset "what the check reads" begin
        types = _wr_types(200)
        # Any shape of function: a chain that is the function's value, a call in
        # each branch, a value named first, one written short.
        chain = "function pick(x, s::Symbol)\n    if s === :m1\n        T1(x)\n" *
                join("    elseif s === :m$k\n        T$k(x)\n" for k in 2:200) * "    end\nend\n"
        calls = "function pick(x, s::Base.Symbol)\n" * join("    s === :m$k && return g$k(x)\n" for k in 1:200) * "end\n"
        named = "function pick(x, s::Symbol)\n" *
                join("    if s === :m$k\n        v = T$k(x)\n        return v\n    end\n" for k in 1:200) * "end\n"
        short = "pick(x, s::Symbol) = " * join("s === :m$k ? T$k(x) : " for k in 1:200) * "nothing\n"
        for text in (chain, calls, named, short)
            @test occursin("pick", _wr_refusal("module Probe\n" * types * text * "end\n"))
        end
        # A setter returns the record it was given, whatever it writes.
        setter = "function setproperty(x::B, s::Symbol, v)\n" *
                 join("    s === :m$k && return set_m$k(x, v)\n" for k in 1:200) * "end\n"
        @test _wr_refusal(setter) == ""
        @test occursin("_assert_no_wide_readers(", read(joinpath(@__DIR__, "..", "src", "Wrapper", "Generator.jl"), String))
    end

    @testset "both generators, a union's names in the record around it" begin
        # GLM's shape, through the text each generator writes.
        for lang in ("c", "cpp")
            dir = mktempdir()
            write(joinpath(dir, "replibuild.toml"),
                  "[project]\nname = \"wide\"\nroot = \"$(escape_string(dir))\"\n[wrap]\nlanguage = \"$lang\"\n[cache]\nenabled = false\n")
            cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
            mem(n, t, off, size; kw...) = merge(Dict{String,Any}("name" => n, "c_type" => t, "julia_type" => t, "offset" => off, "size" => size),
                                                Dict{String,Any}(String(k) => v for (k, v) in kw))
            rec(kind, size, members; kw...) = merge(Dict{String,Any}("kind" => kind, "byte_size" => size, "scope" => "", "base_classes" => Any[],
                                                                     "members" => members), Dict{String,Any}(String(k) => v for (k, v) in kw))
            structs = Dict{String,Any}()
            for k in 1:80
                structs["T$k"] = rec("struct", "0x4", Any[Dict{String,Any}("name" => "tag", "c_type" => "int", "julia_type" => "Cint", "offset" => "0x0", "size" => 4)])
                structs["Many_anon1_anon$k"] = rec("struct", "0x4", Any[mem("m$k", "T$k", "0x0", 4)]; anonymous = true)
            end
            structs["Many_anon1"] = rec("union", "0x4", Any[mem("_anon$k", "Many_anon1_anon$k", "0x0", 4; anonymous_member = true) for k in 1:80]; anonymous = true)
            structs["Many"] = rec("struct", "0x4", Any[mem("_anon1", "Many_anon1", "0x0", 4; anonymous_member = true)])
            md = Dict{String,Any}(
                "functions" => Any[Dict{String,Any}("name" => "seen", "mangled" => "seen", "demangled" => "seen", "class" => "",
                    "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true, "exported" => true, "has_object_pointer" => false,
                    "parameters" => Any[Dict{String,Any}("name" => "m", "c_type" => "const Many*", "julia_type" => "Ptr{Many}")],
                    "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint"))],
                "struct_definitions" => structs, "globals" => Dict{String,Any}(), "timestamp" => "2026-12-31T00:00:00")
            lib = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
            f = lang == "c" ? _WR_W.generate_introspective_module_c : _WR_W.generate_introspective_module_cpp
            out = redirect_stdout(() -> f(cfg, lib, md, "Wide", _WR_W.create_type_registry(cfg), false), devnull)
            text = out isa Tuple ? String(first(out)) : String(out)
            @test (lang, _wr_refusal(text)) == (lang, "")
            for name in ("Many", "Many_anon1")
                @test (lang, name, occursin("Base.getproperty(x::$name, s::Symbol) = _rb_member(x, Base.Val(s))", text)) == (lang, name, true)
                @test (lang, name, occursin("function _rb_member(x::$name, ::Base.Val{:m77})", text)) == (lang, name, true)
            end
            @test _WR_W._assert_wrapper_loadable(text, "Wide") === nothing
        end
    end
end
