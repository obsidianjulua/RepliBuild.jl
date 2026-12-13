#!/usr/bin/env julia
# test/test_member_receivers.jl — member functions of DIFFERENT classes under
# one Julia name (2026-12-12).
#
# `[wrap.rename]` may give several functions one name, and they become methods
# of one Julia function told apart by their argument types. A member's object
# was always `this::Any`, so the members of two classes renamed to one name
# were one signature: the dedup kept the last, and it ran on the other class's
# objects (`get_value(A(1)) == 101`, `B::get`'s answer, for `A::get` and
# `B::get` renamed to `get_value`; Boost.Multiprecision lost 90 members so).
#
# Two rules:
#   * `_integer_width_overloads` / `_receiver_collision_groups`: where members
#     of different classes share a name and signature, each receiver is
#     strict, its class's object (with the classes that begin with it), in
#     the prediction and in the loop;
#   * `_dedup_method_chunks(…; refuse)`: those whose objects that cannot tell
#     apart (a class with no Julia type) are bound by none, one stub naming
#     them, before the name rule and `distinct`.
#
# No toolchain: the prediction on synthetic rows, the dedup on synthetic
# chunks, then the C++ generator on synthetic metadata.
#
# Negative check: make `_receiver_collision_groups` return nothing (`return
# out` right after `out = …`) and "two classes" fails on its first line, and
# the generated module defines one `get_value`.

using Test
using Libdl
using RepliBuild

const _MR_W = RepliBuild.Wrapper

function _mr_func(name, mangled, class, params; ret = ("int", "Cint"), static = false, listed = true)
    this = ("this", "const $(last(split(class, "::")))*", "Ptr{$(last(split(class, "::")))}")
    ps = (listed && !static) ? [this; params] : params
    return Dict{String,Any}(
        "name" => name, "mangled" => mangled, "demangled" => "$class::$name()",
        "class" => class, "is_method" => true, "is_vararg" => false, "is_noexcept" => false,
        "exported" => true, "has_object_pointer" => !static,
        "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j) for (n, c, j) in ps],
        "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))
end

const _MR_A = "_ZNK1r1A3getEv"
const _MR_B = "_ZNK1r1B3getEv"
const _MR_C = "_ZNK1r1C3getEv"
const _MR_D = "_ZNK1r1D3getEv"

# Renames as `[wrap.rename]` gives them, for the prediction's names.
_mr_renamed(f, table) = first(_MR_W.with_renames(f, table))

@testset "members of different classes under one name" begin
    bound = t -> t in ("A", "B", "D")
    derived = t -> t == "A" ? ["D"] : String[]
    function pred(fs; table = Dict("r_*_get" => "get_value"), derived = derived, bound = bound)
        refused = Dict{String,Vector{String}}()
        strict = _mr_renamed(table) do
            _MR_W._integer_width_overloads(fs, Set{String}(), (jt, ct) -> String(jt);
                                           bound, derived, refused)
        end
        return (strict, refused)
    end
    a = _mr_func("get", _MR_A, "r::A", [])
    b = _mr_func("get", _MR_B, "r::B", [])

    @testset "two classes" begin
        (strict, refused) = pred(Any[a, b])
        @test strict == Dict(_MR_A => Set([1]), _MR_B => Set([1]))
        @test isempty(refused)
        @test pred(Any[b, a]) == (strict, refused)                      # in either order
        # each receiver is spelled as its class's object
        sp = ct -> _MR_W._strict_param_spelling(ct; bound, derived)
        @test sp("Ptr{B}") == "Union{Ptr{B}, Ref{B}, AbstractVector{B}}"
        @test sp("Ptr{A}") == "Union{Ptr{A}, Ref{A}, AbstractVector{A}, Ptr{D}, Ref{D}, AbstractVector{D}}"
        # a parameter is spelled as it always was: `derived` is the receiver's
        @test _MR_W._strict_param_spelling("Ptr{A}"; bound) == "Union{Ptr{A}, Ref{A}, AbstractVector{A}}"
    end

    @testset "three classes" begin
        c = _mr_func("get", _MR_C, "r::C", [])
        (strict, refused) = pred(Any[a, b, c]; bound = t -> t in ("A", "B", "C"))
        @test strict == Dict(_MR_A => Set([1]), _MR_B => Set([1]), _MR_C => Set([1]))
        @test isempty(refused)
    end

    @testset "a class the module emits no type for" begin
        # listed: `Ptr{C}` for a `C` nothing emits is `Any`
        c = _mr_func("get", _MR_C, "r::C", [])
        (strict, refused) = pred(Any[a, b, c])
        @test strict == Dict(_MR_A => Set([1]), _MR_B => Set([1]), _MR_C => Set([1]))
        @test refused == Dict(_MR_C => sort([_MR_A, _MR_B, _MR_C]))
        # injected: the definition says there is a receiver, the class has no
        # type, and the loop puts an untyped one in front (position 0)
        ci = _mr_func("get", _MR_C, "r::C", []; listed = false)
        (strict, refused) = pred(Any[a, b, ci])
        @test strict == Dict(_MR_A => Set([1]), _MR_B => Set([1]), _MR_C => Set([0]))
        @test refused == Dict(_MR_C => sort([_MR_A, _MR_B, _MR_C]))
        # two classes spelled alike (both untyped): both refused
        c2 = _mr_func("get", "_ZNK1r2C23getEv", "r::C2", []; listed = false)
        (_, refused) = pred(Any[ci, c2])
        @test refused == Dict(_MR_C => sort([_MR_C, "_ZNK1r2C23getEv"]), "_ZNK1r2C23getEv" => sort([_MR_C, "_ZNK1r2C23getEv"]))
    end

    @testset "a derived and a base class" begin
        d = _mr_func("get", _MR_D, "r::D", [])
        (strict, refused) = pred(Any[a, d])
        @test strict == Dict(_MR_A => Set([1]), _MR_D => Set([1]))
        @test isempty(refused)                     # D's own member is the more specific method
        # the base's member takes the derived class's object, the derived
        # class's member is more specific for it
        @eval module _MRDispatch
            struct A; v::Cint; end
            struct D; v::Cint; end
            f(this::Union{Ptr{A}, Ref{A}, AbstractVector{A}, Ptr{D}, Ref{D}, AbstractVector{D}}) = :A
            g(this::Union{Ptr{A}, Ref{A}, AbstractVector{A}, Ptr{D}, Ref{D}, AbstractVector{D}}) = :A
            g(this::Union{Ptr{D}, Ref{D}, AbstractVector{D}}) = :D
        end
        M = getfield(@__MODULE__, :_MRDispatch)
        @test M.f(Ref(M.D(1))) === :A               # D's object reaches A's member
        @test M.g(Ref(M.D(1))) === :D               # unless D has its own
        @test M.g(Ref(M.A(1))) === :A
        @test_throws MethodError M.g(Ptr{Cvoid}(0))  # an untyped handle matches none
    end

    @testset "overloads of one class beside another class's member" begin
        ai = _mr_func("scale", "_ZNK1r1A5scaleEi", "r::A", [("k", "int", "Cint")])
        al = _mr_func("scale", "_ZNK1r1A5scaleEx", "r::A", [("k", "long long", "Clonglong")])
        bi = _mr_func("scale", "_ZNK1r1B5scaleEi", "r::B", [("k", "int", "Cint")])
        (strict, refused) = pred(Any[ai, al, bi]; table = Dict("r_*_scale" => "scale"))
        @test strict == Dict("_ZNK1r1A5scaleEi" => Set([1, 2]), "_ZNK1r1A5scaleEx" => Set([1, 2]),
                             "_ZNK1r1B5scaleEi" => Set([1, 2]))
        @test isempty(refused)
        # one class's overloads alone: the receiver stays `::Any`, as before
        (strict, _) = pred(Any[ai, al]; table = Dict("r_*_scale" => "scale"))
        @test strict == Dict("_ZNK1r1A5scaleEi" => Set([2]), "_ZNK1r1A5scaleEx" => Set([2]))
    end

    @testset "a default-argument entry point of such a member" begin
        # `_apply_default_argument_identity!` gives the entry the member's
        # class and name and names its first parameter `this`
        da = _mr_func("scaled", "_ZN18replibuild_default2d0EPN1r1AE", "r::A", [])
        db = _mr_func("scaled", "_ZN18replibuild_default2d1EPN1r1BE", "r::B", [])
        da["default_arguments"] = Dict{String,Any}("of" => "_ZNK1r1A6scaledEi", "omitted" => 1)
        db["default_arguments"] = Dict{String,Any}("of" => "_ZNK1r1B6scaledEi", "omitted" => 1)
        (strict, refused) = pred(Any[da, db]; table = Dict("r_*_scaled" => "scaled"))
        @test strict == Dict("_ZN18replibuild_default2d0EPN1r1AE" => Set([1]),
                             "_ZN18replibuild_default2d1EPN1r1BE" => Set([1]))
        @test isempty(refused)
    end

    @testset "what has no such collision is as it was" begin
        # not renamed: two names
        @test pred(Any[a, b]; table = Dict{String,String}()) == (Dict{String,Set{Int}}(), Dict{String,Vector{String}}())
        # one class's entries: its destructor variants, a base's `this` type
        # on one of them (tinyxml2's `~XMLComment`)
        d1 = _mr_func("~A", "_ZN1r1AD1Ev", "r::A", [])
        d2 = _mr_func("~A", "_ZN1r1AD2Ev", "r::A", [])
        d2["parameters"][1]["julia_type"] = "Ptr{D}"
        @test pred(Any[d1, d2]; table = Dict{String,String}()) == (Dict{String,Set{Int}}(), Dict{String,Vector{String}}())
        # a member beside a static of its own class: the static's rule, as before
        s = _mr_func("get", "_ZN1r1A3getEPKNS_1BE", "r::A", [("o", "const B*", "Ptr{B}")]; static = true)
        (strict, refused) = pred(Any[a, s]; table = Dict("r_A_get" => "get_value"))
        @test strict == Dict("_ZN1r1A3getEPKNS_1BE" => Set([1]))
        @test isempty(refused)
    end
end

@testset "the dedup: receivers of different classes" begin
    chunk(sym, name, sig) = "# Mangled symbol: `$sym`\nfunction $name($sig)\n    1\nend\n"
    ca = chunk(_MR_A, "get_value", "this::Union{Ptr{A}, Ref{A}}")
    cb = chunk(_MR_B, "get_value", "this::Union{Ptr{B}, Ref{B}}")
    cc = chunk(_MR_C, "get_value", "this::Any")
    group = sort([_MR_A, _MR_B, _MR_C])
    out = _MR_W._dedup_method_chunks([ca, cb, cc]; refuse = Dict(_MR_C => group))
    @test out[1:2] == [ca, cb]
    @test length(out) == 3
    @test occursin("function get_value(arg1::Any)", out[3])
    @test all(s -> occursin(s, out[3]), group)
    @test RepliBuild.Wrapper._is_trap_chunk(out[3])
    # a stub never shadows a function still bound at its signature
    free = "function get_value(x::Any)\n    2\nend\n"
    out = _MR_W._dedup_method_chunks([free, ca, cb, cc]; refuse = Dict(_MR_C => group))
    @test out == [free, ca, cb]
    # nothing refused: as before
    @test _MR_W._dedup_method_chunks([ca, cb]) == [ca, cb]

end

@testset "the wrapper: one method per class" begin
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "memberreceivers"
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
    rec(name; bases = Any[]) = Dict{String,Any}("name" => name, "kind" => "struct", "byte_size" => "0x4",
        "base_classes" => bases,
        "members" => isempty(bases) ? Any[Dict{String,Any}("name" => "v", "c_type" => "int", "julia_type" => "Cint",
                                                           "offset" => "0x0", "size" => 4)] : Any[])
    meta(fs) = Dict{String,Any}(
        "functions" => fs,
        "globals" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}(
            "A" => rec("A"), "B" => rec("B"),
            "D" => rec("D"; bases = Any[Dict{String,Any}("name" => "A", "type" => "A", "offset" => 0)])),
        "record_abi" => Dict{String,Any}())
    gen(fs, table) = first(_MR_W.with_renames(table) do
        _MR_W.generate_introspective_module_cpp(cfg, libref, meta(fs), "MemberReceivers",
                                                _MR_W.create_type_registry(cfg), true)[1]
    end)
    heads(code, name) = sort!([String(m.captures[1]) for m in eachmatch(Regex("^function " * name * "\\(([^\\n]*?)\\)(?:::[^\\n]*)?\$", "m"), code)])
    fs = Any[_mr_func("get", _MR_A, "r::A", []), _mr_func("get", _MR_B, "r::B", []),
             _mr_func("get", _MR_D, "r::D", [])]

    code = gen(fs, Dict("r_*_get" => "get_value"))
    h = heads(code, "get_value")
    @test length(h) == 3
    @test "this::Union{Ptr{B}, Ref{B}, AbstractVector{B}}" in h
    @test "this::Union{Ptr{D}, Ref{D}, AbstractVector{D}}" in h
    @test "this::Union{Ptr{A}, Ref{A}, AbstractVector{A}, Ptr{D}, Ref{D}, AbstractVector{D}}" in h
    @test allunique(_MR_W._method_sig_keys(code))
    @test _MR_W._assert_no_duplicate_methods(code, "MemberReceivers") === nothing
    ex = Meta.parseall(code)
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)

    # a class with no type (its receiver, put in front by the loop, is an
    # untyped pointer): the others are bound, an untyped call is refused
    fs3 = Any[fs[1], fs[2], _mr_func("get", _MR_C, "r::C", []; listed = false)]
    code = gen(fs3, Dict("r_*_get" => "get_value"))
    h = heads(code, "get_value")
    @test length(h) == 3
    @test "arg1::Any" in h
    @test occursin("FFI Safety Trap: cannot call 'get_value'", code)
    @test !occursin("Mangled symbol: `$_MR_C`", code)
    @test allunique(_MR_W._method_sig_keys(code))

    # without the rename: each keeps its own name and its `::Any` receiver
    code = gen(fs, Dict{String,String}())
    @test heads(code, "r_A_get") == ["this::Any"]
    @test heads(code, "r_B_get") == ["this::Any"]
end
