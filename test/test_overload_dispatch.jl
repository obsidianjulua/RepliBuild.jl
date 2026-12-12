#!/usr/bin/env julia
# test/test_overload_dispatch.jl — overloads of one name whose Julia methods
# let an argument reach a C++ function other than the one C++ calls
# (2026-12-11).
#
# `_receiver_overload_positions`: where a member function takes its object, a
# static or free function of the same name and as many arguments takes no
# untyped pointer (`_untyped_pointer_dropped`). A `std::string` parameter's
# spelling also takes a `Ptr{Cvoid}`, more specifically than the member's
# `::Any` receiver, and POCO's `RegularExpression::match(re, s)` ran the
# static `match(subject, pattern)` with the object read as a `std::string`.
#
# No toolchain: the helpers on synthetic rows, then the C++ generator on
# synthetic metadata. The live calls are devtests'
# test_overload_dispatch_live.jl.
#
# Negative check: make `_receiver_overload_positions` return an empty Dict
# and "where another overload takes its receiver" and "a static's string
# beside the member's object" fail.

using Test
using Libdl
using RepliBuild

const _OD_W = RepliBuild.Wrapper

const _OD_STR = "basic_string<char, std::char_traits<char>, std::allocator<char> >"

function _od_func(name, mangled, demangled, params; class = "od::RE", method = true, static = false,
                  ret = ("int", "Cint"))
    return Dict{String,Any}(
        "name" => name, "mangled" => mangled, "demangled" => demangled,
        "class" => class, "is_method" => method, "is_vararg" => false, "is_noexcept" => false,
        "exported" => true, "has_object_pointer" => method && !static,
        "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j) for (n, c, j) in params],
        "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))
end

const _OD_THIS = ("this", "const RE*", "Ptr{RE}")
const _OD_S = ("subject", "const $_OD_STR&", "Ref{$_OD_STR}")
const _OD_P = ("pattern", "const $_OD_STR&", "Ref{$_OD_STR}")

# RegularExpression::match(const std::string&) const, and the static
# match(const std::string&, const std::string&).
_od_member() = _od_func("match", "_ZNK2od2RE5matchERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE",
                        "od::RE::match(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > const&) const",
                        [_OD_THIS, _OD_S])
_od_static() = _od_func("match", "_ZN2od2RE5matchERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEES8_",
                        "od::RE::match(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > const&, " *
                        "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > const&)",
                        [_OD_S, _OD_P]; static = true)

@testset "overloads Julia's dispatch must not mix up" begin

    @testset "an untyped pointer leaves a Union" begin
        d = _OD_W._untyped_pointer_dropped
        @test d("Union{AbstractString, Ptr{Cvoid}, RepliBuild.STLWrappers.CppString}") ==
              "Union{AbstractString, RepliBuild.STLWrappers.CppString}"
        @test d("Union{Vector{Int32}, Ptr{Cvoid}, NTuple{24, UInt8}}") == "Union{Vector{Int32}, NTuple{24, UInt8}}"
        @test d("Union{Ptr{Nothing}, AbstractString}") == "Union{AbstractString}"
        # nothing else moves: a typed pointer, `Any`, a bare pointer, a Union without one
        for s in ("Any", "Ptr{Cvoid}", "Integer", "Union{Ptr{RE}, Ref{RE}}", "Union{AbstractString, Cstring}")
            @test d(s) == s
        end
        @test Meta.parse(d(_OD_W._STD_STRING_PARAM)) isa Expr
    end

    @testset "where another overload takes its receiver" begin
        pos(fs) = _OD_W._receiver_overload_positions(fs, Set{String}())
        m, s = _od_member(), _od_static()
        # the static's first argument faces the member's object; the member has none
        @test pos(Any[m, s]) == Dict(s["mangled"] => Set([1]))
        @test pos(Any[s, m]) == pos(Any[m, s])
        # a receiver the loop injects (no `this` listed) is one too
        mi = deepcopy(m); popfirst!(mi["parameters"]); mi["has_object_pointer"] = true
        @test pos(Any[mi, s]) == Dict(s["mangled"] => Set([1]))
        # another number of arguments, another name, no member at all: nothing
        s3 = _od_func("match", "_ZN2od2RE5matchE3", "od::RE::match(a, b, c)", [_OD_S, _OD_P, ("o", "int", "Cint")]; static = true)
        @test isempty(pos(Any[m, s3]))
        @test isempty(pos(Any[m, _od_func("find", "_ZN2od2RE4findE", "od::RE::find(a, b)", [_OD_S, _OD_P]; static = true)]))
        @test isempty(pos(Any[s, s3]))
        # two members: a receiver beside a receiver is not this
        m2 = _od_func("match", "_ZNK2od2RE5matchEi", "od::RE::match(int) const", [_OD_THIS, ("o", "int", "Cint")])
        @test isempty(pos(Any[m, m2]))
    end

    @testset "the wrapper" begin
        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "overloaddispatch"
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
        leaf(path, ct, off) = Dict{String,Any}("path" => path, "c_type" => ct, "offset" => off, "size" => 8)
        strlay = Dict{String,Any}("char_type" => "char", "destructor" => "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEED4Ev",
                                  "constructor" => "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEC4EPKcmRKS3_",
                                  "leaves" => Any[leaf("_M_dataplus._M_p", "char*", 0), leaf("_M_string_length", "size_t", 8)])
        rec(name) = Dict{String,Any}("name" => name, "kind" => "class", "byte_size" => "0x40",
                                     "members" => Any[Dict{String,Any}("name" => "v", "c_type" => "int", "julia_type" => "Cint",
                                                                       "offset" => "0x0", "size" => 4)])
        functions = Any[
            _od_member(), _od_static(),
            # a static that faces no member: its string keeps the untyped pointer
            _od_func("find", "_ZN2od2RE4findERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE",
                     "od::RE::find(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > const&)",
                     [_OD_S]; static = true),
        ]
        meta = Dict{String,Any}(
            "functions" => functions, "globals" => Dict{String,Any}(),
            "struct_definitions" => Dict{String,Any}("RE" => rec("RE")),
            "record_abi" => Dict{String,Any}(_OD_STR => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20",
                                                                         "string_layout" => strlay)))
        gen() = (res = _OD_W.generate_introspective_module_cpp(cfg, libref, deepcopy(meta), "OverloadDispatch",
                                                               _OD_W.create_type_registry(cfg), true);
                 res isa Tuple ? String(first(res)) : String(res))
        code = gen()
        heads(name) = sort!([String(m.captures[1]) for m in eachmatch(Regex("^function " * name * "\\(([^\\n]*?)\\)(?:::[^\\n]*)?\$", "m"), code)])
        ex = Meta.parseall(code)
        @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)

        @testset "a static's string beside the member's object" begin
            h = heads("od_RE_match")
            @test length(h) == 2
            # the static's first argument takes no untyped pointer: that is the object
            @test "subject::Union{AbstractString, RepliBuild.STLWrappers.CppString}, pattern::$(_OD_W._STD_STRING_PARAM)" in h
            # the member's receiver and its own string are what they were
            @test "this::Any, subject::$(_OD_W._STD_STRING_PARAM)" in h
            # a static no member faces keeps it
            @test heads("od_RE_find") == ["subject::$(_OD_W._STD_STRING_PARAM)"]
            # Julia sends each argument where C++ does
            mod = Module()
            Core.eval(mod, :(module STLWrappers; struct CppString end; end))
            Core.eval(mod, :(const RepliBuild = $(mod)))
            for s in h
                Core.eval(mod, Meta.parse("f($s) = $(repr(startswith(s, "this") ? :member : :static))"))
            end
            f = mod.f
            @test Base.invokelatest(f, Ptr{Cvoid}(1), "x") === :member
            @test Base.invokelatest(f, Ptr{Int}(1), "x") === :member
            @test Base.invokelatest(f, "x", "y") === :static
            @test Base.invokelatest(f, "x", Ptr{Cvoid}(1)) === :static
        end
    end
end
