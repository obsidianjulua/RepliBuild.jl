# test/test_complex_members.jl — std::array members, and Julia's complex numbers where C++
# takes a std::complex (2026-12-25). Toolchain-free: metadata and IR shaped like clang 23's.
#
#   * A `std::array` a data member is gets a row like one a function names
#     (`OwnershipUnit.member_kind`, `:fixed`): a row of facts, which compiles no
#     function, filed for the members alone. Its struct then converts to its tuple and
#     back (`_fixed_convert_chunk`), and `setmember!` takes the tuple.
#   * Which C++ type is a `std::complex` has one answer, `_complex_julia_type`: the full
#     name the compiler (or the definition's scope) gives, and the size of two reals. Lists,
#     arrays, views, containers and parameters all ask it.
#   * A position that newly takes a Julia number is told apart from every sibling
#     overload: "Julia's dispatch, before and after" calls every combination.
#
# The live calls are devtests' test_complex_members_live.jl.

using Test
using RepliBuild

const _CM_FG = RepliBuild.JLCSIRGenerator.FunctionGen
const _CM_OU = RepliBuild.OwnershipUnit
const _CM_W = RepliBuild.Wrapper
const _CM_A = RepliBuild.CxxArrays
const _CM_M = RepliBuild.CxxMembers
const _CM_JIT = RepliBuild.JITManager

_cm_m(name, c, off, size; kw...) = merge!(Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => c, "offset" => off, "size" => size),
                                          Dict{String,Any}(String(k) => v for (k, v) in kw))
_cm_rec(size, ms...; scope = "cm", kw...) = merge!(Dict{String,Any}("kind" => "struct", "byte_size" => size, "scope" => scope, "scopes" => Any[scope],
    "members" => Any[ms...], "decl_files" => Any["/cm/cm.hpp"]), Dict{String,Any}(String(k) => v for (k, v) in kw))
const _CM_A3 = "array<int, 3UL>"
const _CM_A2 = "array<double, 2UL>"
const _CM_FNS = Any[Dict{String,Any}("name" => "sum", "mangled" => "_ZN2cm3sumERKSt5arrayIdLm2EE", "demangled" => "cm::sum(std::array<double, 2ul> const&)",
    "class" => "cm", "is_method" => false, "parameters" => Any[Dict{String,Any}("name" => "a", "c_type" => "const $_CM_A2&", "julia_type" => "Ref{$_CM_A2}")],
    "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint"))]
_cm_structs() = Dict{String,Any}(
    "Frame" => _cm_rec(128, _cm_m("dims", _CM_A3, 0, 12; type_scope = "std"), _cm_m("origin", _CM_A2, 16, 16; type_scope = "std"),
                       _cm_m("again", _CM_A3, 32, 12; type_scope = "std"), _cm_m("look", "array<int, 5UL>", 44, 24; type_scope = "cm"),
                       _cm_m("names", "array<std::string, 2UL>", 72, 64; nontrivial = true, type_scope = "std"),
                       _cm_m("many", "$_CM_A3[2]", 72, 24; type_scope = "std")),
    _CM_A3 => _cm_rec(12, _cm_m("_M_elems", "int[3]", 0, 12); scope = "std", toolchain = true))

@testset "a std::array member is asked about like one a function names" begin
    kind(c; nontrivial = false) = _CM_OU.member_kind(c, Dict{String,Any}(); nontrivial, demangle = _ -> nothing)
    @test kind(_CM_A3) == kind("const $_CM_A3") == (:fixed, _CM_A3)
    # One C++ does not copy as its bytes is no tuple; neither is a C array of them, nor a pointer.
    @test all(c -> kind(c) === nothing, ("$_CM_A3[2]", "$_CM_A3*", "$_CM_A3&", "int", "complex<double>"))
    @test kind("array<std::string, 2UL>"; nontrivial = true) === nothing

    plan(fns) = _CM_OU.plan(fns, _cm_structs(), Dict{String,Any}(); demangle = _ -> nothing)
    p = plan(_CM_FNS)
    mine = Dict(r["member_key"] => r for r in p["candidates"] if get(r, "member_only", false) == true)
    @test sort!(collect(keys(mine))) == [_CM_A3, "array<int, 5UL>"]
    r = mine[_CM_A3]
    @test (r["key"], r["expr"], r["headers"]) == ("member $_CM_A3", "std::$_CM_A3", ["/cm/cm.hpp"])
    @test _CM_OU.row_kind(r) === :fixed && _CM_OU.row_helpers(r) == ()            # facts, and no function
    @test mine["array<int, 5UL>"]["expr"] == "cm::array<int, 5UL>"                # its own scope: never the standard one
    # The one a function names keeps its rows, and the member adds none.
    bare = _CM_OU.plan(_CM_FNS, Dict{String,Any}(), Dict{String,Any}(); demangle = _ -> nothing)["candidates"]
    @test [r["expr"] for r in p["candidates"] if r["key"] == _CM_A2] == [r["expr"] for r in bare]

    text = _CM_OU.unit_text(["/cm/cm.hpp"], p["candidates"])
    id = Int(r["id"])
    @test occursin("\nRB_OWN_SEEN_ROW($id, std::$_CM_A3) RB_OWN_FIXED_FACTS($id, replibuild_force::fixed_of<std::$_CM_A3>::type)   // ", text)
    @test occursin(_CM_OU.FIXED_PREAMBLE, text) && occursin(_CM_OU.MEMBER_PREAMBLE, text)
    @test Set(values(_CM_OU.row_of_line(text))) == Set(Int(r["id"]) for r in p["candidates"])

    # What a compiled unit states, as clang writes it.
    l(n) = "Ly$(n)E"
    ir = tempname() * ".ll"
    open(ir, "w") do io
        for r in p["candidates"]
            (size, codes) = r["key"] == _CM_A2 ? (16, (1, 2, 8, 8, 4)) : r === mine[_CM_A3] ? (12, (1, 3, 4, 4, 2)) : (24, (0, 24, 4, 12))
            println(io, "define weak_odr void @_ZN16replibuild_force9own_factsI$(l(r["id"]))$(l(size))$(l(4))$(l(14))EEvv() {")
            foreach(h -> println(io, "define i32 @$(_CM_OU.helper(h, r["id"]))(ptr %0) {"), _CM_OU.row_helpers(r))
            println(io, "define weak_odr void @_ZN16replibuild_force11fixed_factsI$(l(r["id"]))$(l(1))NS_11fixed_codesIJ$(join(l.(codes)))EEEEEvv() {")
        end
    end
    own = _CM_OU.metadata(_CM_OU.checked!(Dict{String,Any}("rows" => _CM_OU.winners(p["candidates"]), "skipped" => Any[]), ir), _cm_structs(), Dict{String,Any}())
    t = own["members"]["types"]
    @test collect(keys(t)) == [_CM_A3]
    @test (t[_CM_A3]["how"], t[_CM_A3]["counts"], t[_CM_A3]["size"], t[_CM_A3]["scope"], t[_CM_A3]["version"]) == ("fixed", [3], 12, "std", _CM_OU.FIXED_VERSION)
    # Nothing a call is decided by moved, and what is no such array says so under the members.
    @test collect(keys(own["fixed_arrays"])) == [_CM_A2] && isempty(own["types"]) && isempty(own["skipped"]) && !haskey(own, "not_fixed_arrays")
    @test own["members"]["skipped"] == [Dict{String,Any}("key" => "array<int, 5UL>", "reason" => _CM_OU.NOT_FIXED)]

    # The wrapper: the struct and its tuple, for a member's type as for a function's.
    chunk(own_) = _CM_W._fixed_convert_chunk("\nstruct array_int_3UL\n", _cm_structs(),
        _CM_W._fixed_with_members(get(own_, "fixed_arrays", Dict{String,Any}()), get(own_, "members", Dict{String,Any}()), _cm_structs()), ==("array_int_3UL"))
    @test occursin("\nRepliBuild.CxxArrays.twin(::Type{array_int_3UL}) = NTuple{3, Int32}\n", chunk(own))
    @test isempty(chunk(filter(kv -> first(kv) != "members", own)))                # metadata from before
    other = deepcopy(own); other["members"]["types"][_CM_A3]["scope"] = "lib"
    @test isempty(chunk(other))                                                    # another type of that name
end

@testset "which C++ type is a std::complex" begin
    c = _CM_W._complex_julia_type
    @test c("std::complex<double>", 16) == c("std::__1::complex<double>", 16) == "Base.ComplexF64"
    @test c("std::complex<float>", 8) == "Base.ComplexF32"
    for (t, n) in (("std::complex<double>", 8), ("std::complex<long double>", 32), ("lib::complex<double>", 16), ("complex<double>", 16),
                   ("std::complex<int>", 8), ("std::vector<std::complex<double>>", 24), (nothing, 16))
        @test c(t, n) === nothing
    end
    s(scope, size; kw...) = _cm_rec(size; scope, kw...)
    r = _CM_W._complex_struct_type
    @test r("complex<double>", s("std", "0x10")) == r("std::complex<double>", s("", "0x10")) == "Base.ComplexF64"
    @test r("complex<double>", s("lib", "0x10")) === r("lib::complex<double>", s("", "0x10")) === nothing
    @test r("complex<double>", s("std", "0x10"; conflict = true)) === nothing
    @test r("complex<double>", delete!(s("std", "0x10"), "scope")) === nothing     # whose it is, is not known
end

# ── The wrapper, and Julia's dispatch over it ────────────────────────────────

_cm_vec(e) = "vector<$e, std::allocator<$e> >"
_cm_span(e) = "span<$e, 18446744073709551615UL>"
_cm_list(e) = "initializer_list<$e>"
const _CM_D = "std::complex<double>"
const _CM_F = "std::complex<float>"
_cm_ref(t) = ("const $t&", "Ref{$t}")
# kind => (C type, Julia type in the metadata, the demangler's spelling)
const _CM_P = Dict{Symbol,NTuple{3,String}}(
    :z => ("complex<double>", "complex<double>", _CM_D), :zr => (_cm_ref("complex<double>")..., "$_CM_D const&"),
    :zw => ("complex<double>&", "Ref{complex<double>}", "$_CM_D&"),
    :c => ("complex<float>", "complex<float>", _CM_F), :cr => (_cm_ref("complex<float>")..., "$_CM_F const&"),
    :zv => (_cm_ref(_cm_vec(_CM_D))..., "std::$(_cm_vec(_CM_D)) const&"), :cv => (_cm_ref(_cm_vec(_CM_F))..., "std::$(_cm_vec(_CM_F)) const&"),
    :zvw => ("$(_cm_vec(_CM_D))&", "Ref{$(_cm_vec(_CM_D))}", "std::$(_cm_vec(_CM_D))&"),
    :dv => (_cm_ref(_cm_vec("double"))..., "std::$(_cm_vec("double")) const&"),
    :zp => ("const complex<double>*", "Ptr{complex<double>}", "$_CM_D const*"), :zC => ("complex double*", "Ptr{ComplexF64}", "double _Complex*"),
    :Cz => ("complex double", "ComplexF64", "double _Complex"),
    :zl => (_cm_list(_CM_D), _cm_list(_CM_D), "std::$(_cm_list(_CM_D))"), :dl => (_cm_list("double"), _cm_list("double"), "std::$(_cm_list("double"))"),
    :zs => (_cm_ref(_cm_span("const $_CM_D"))..., "std::$(_cm_span("$_CM_D const")) const&"),
    :ds => (_cm_ref(_cm_span("const double"))..., "std::$(_cm_span("double const")) const&"),
    :zL => (_cm_ref("list<$_CM_D>")..., "std::list<$_CM_D> const&"), :opt => (_cm_ref("optional<$_CM_D>")..., "std::optional<$_CM_D> const&"),
    :d => ("double", "Cdouble", "double"), :i => ("int", "Cint", "int"), :pt => ("Pt", "Pt", "cm::Pt"), :ptr => (_cm_ref("Pt")..., "cm::Pt const&"),
    :any => ("const void*", "Ptr{Cvoid}", "void const*"), :e => ("Mode", "Mode", "cm::Mode"))
const _CM_SETS = [
    "alone" => [[:z]], "aloner" => [[:zr]], "alonew" => [[:zw]], "alonev" => [[:zv]], "alonevw" => [[:zvw]], "alones" => [[:zs]],
    "zd" => [[:z], [:d]], "zi" => [[:zr], [:i]], "zc" => [[:z], [:c]], "zcr" => [[:zr], [:cr]], "zcd" => [[:z], [:c], [:d]],
    "mixed" => [[:z], [:zw]], "twins" => [[:zr], [:pt]], "zptr" => [[:z], [:ptr]], "zany" => [[:zr], [:any]], "ze" => [[:z], [:e]],
    "zC" => [[:z], [:Cz]], "zpp" => [[:z], [:zp]], "zopt" => [[:z], [:opt]], "zzv" => [[:z], [:zv]], "zzl" => [[:zr], [:zl]],
    "vv" => [[:zv], [:cv]], "vd" => [[:zv], [:dv]], "vp" => [[:zv], [:zp]], "vC" => [[:zv], [:zC]], "vwC" => [[:zvw], [:zC]], "vl" => [[:zv], [:zl]],
    "vs" => [[:zv], [:zs]], "vL" => [[:zv], [:zL]], "vopt" => [[:zv], [:opt]], "vany" => [[:zv], [:any]], "three" => [[:zv], [:cv], [:dv]],
    "sd" => [[:zs], [:ds]], "sp" => [[:zs], [:zp]], "sC" => [[:zs], [:zC]], "sl" => [[:zs], [:zl]], "sL" => [[:zs], [:zL]], "sdC" => [[:zs], [:ds], [:zC]],
    "ll" => [[:zl], [:dl]], "lC" => [[:zl], [:zC]],
    "second" => [[:z, :i], [:z, :d]], "crossed" => [[:z, :d], [:d, :z]], "other" => [[:zr, :ptr], [:ptr, :zr]], "vsecond" => [[:zv, :z], [:dv, :z]]]

_cm_sym(name, i, ps) = "_Z$(length(name))$(name)_$(i)_$(join(ps, '_'))"
_cm_kinds(id; size = 24, ends = true) = Dict{String,Any}("size" => size, "align" => 8, "ends" => ends, "copy" => true, "move" => true, "bitwise" => !ends,
    "end_symbol" => "replibuild_own_end_$id", "copy_symbol" => "replibuild_own_copy_$id", "move_symbol" => "replibuild_own_move_$id")
_cm_leaf(e) = e == _CM_D ? Dict{String,Any}("size" => 16, "align" => 8, "kind" => 12, "type" => _CM_D) :
              e == _CM_F ? Dict{String,Any}("size" => 8, "align" => 4, "kind" => 12, "type" => _CM_F) :
                           Dict{String,Any}("size" => 8, "align" => 8, "kind" => 4, "type" => "double")
_cm_array(id, e; view = false) = merge!(_cm_kinds(id; size = view ? 16 : 24, ends = !view), Dict{String,Any}("version" => 1, "make_symbol" => "replibuild_own_arrmake_$id",
    "data_symbol" => "replibuild_own_arrdata_$id", "builds" => true, "view" => view, "text" => false, "plain" => true, "writes" => false, "depth" => 1,
    "strides" => Any[], "leaf" => _cm_leaf(e)))
_cm_listof(id, e) = Dict{String,Any}("version" => 1, "size" => 16, "align" => 8, "symbol" => "replibuild_own_listmake_$id", "from" => "x",
    "elem" => merge!(_cm_leaf(e), Dict{String,Any}("plain" => true, "copy" => true, "ends" => false, "text" => false, "list" => false)))
_cm_container(id, form, type, size) = merge!(_cm_kinds(id; size), Dict{String,Any}("version" => 1, "form" => form, "type" => type, "builds" => true, "assigns" => true,
    "parts" => Any[merge!(Dict{String,Any}("class" => _CM_OU.PART_PLAIN), _cm_leaf(_CM_D))],
    "where_symbol" => "replibuild_own_ctrwhere_$id", "make_symbol" => "replibuild_own_ctrmake_$id", "assign_symbol" => "replibuild_own_ctrassign_$id"))
_cm_words(e, j) = _cm_rec("0x10", merge!(_cm_m("p", "const $e*", "0x0", 8), Dict{String,Any}("julia_type" => j)),
                          merge!(_cm_m("n", "size_t", "0x8", 8), Dict{String,Any}("julia_type" => "Csize_t")); scope = "std", toolchain = true)
function _cm_metadata(; sets = _CM_SETS, structs = true)
    fns = Any[]
    for (name, members) in sets, (i, ps) in enumerate(members)
        push!(fns, Dict{String,Any}("name" => String(name), "mangled" => _cm_sym(name, i, ps), "demangled" => "$name($(join((_CM_P[p][3] for p in ps), ", ")))",
            "class" => "", "is_method" => false, "is_vararg" => false, "is_noexcept" => false, "has_object_pointer" => false, "parameters_source" => "dwarf",
            "return_type_source" => "dwarf", "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint"),
            "parameters" => Any[Dict{String,Any}("name" => "a$k", "c_type" => _CM_P[p][1], "julia_type" => _CM_P[p][2], "position" => k - 1) for (k, p) in enumerate(ps)]))
    end
    jm(name, c, off, size, j) = merge!(_cm_m(name, c, off, size), Dict{String,Any}("julia_type" => j))
    ss = Dict{String,Any}(
        "Pt" => _cm_rec("0x10", jm("x", "long long", "0x0", 8, "Clonglong"), jm("y", "double", "0x8", 8, "Cdouble")),
        _cm_list(_CM_D) => _cm_words(_CM_D, "Ptr{Cvoid}"), _cm_list("double") => _cm_words("double", "Ptr{Cdouble}"),
        "__enum__Mode" => Dict{String,Any}("kind" => "enum", "name" => "Mode", "underlying_type" => "Cint", "byte_size" => "0x4", "scope" => "cm",
            "enumerators" => Any[Dict{String,Any}("name" => "Off", "value" => 0), Dict{String,Any}("name" => "On", "value" => 7)]))
    structs && merge!(ss, Dict{String,Any}(
        "complex<double>" => _cm_rec("0x10", jm("_M_value", "complex double", "0x0", 16, "ComplexF64"); scope = "std", toolchain = true),
        "complex<float>" => _cm_rec("0x8", jm("_M_value", "complex float", "0x0", 8, "ComplexF32"); scope = "std", toolchain = true)))
    byref(n) = Dict{String,Any}("byte_size" => n, "pass" => "reference", "scope" => "std")
    abi = Dict{String,Any}(_cm_vec(e) => byref("0x18") for e in (_CM_D, _CM_F, "double"))
    abi["list<$_CM_D>"] = byref("0x18")
    abi["optional<$_CM_D>"] = Dict{String,Any}("byte_size" => "0x18", "pass" => "value", "scope" => "std")
    own = Dict{String,Any}("skipped" => Any[], "types" => Dict{String,Any}(),
        "arrays" => Dict{String,Any}(_cm_vec(_CM_D) => _cm_array(1, _CM_D), _cm_vec(_CM_F) => _cm_array(2, _CM_F), _cm_vec("double") => _cm_array(3, "double")),
        "lists" => Dict{String,Any}(_cm_list(_CM_D) => _cm_listof(4, _CM_D), _cm_list("double") => _cm_listof(5, "double")),
        "element_views" => Dict{String,Any}(_cm_span("const $_CM_D") => _cm_array(6, _CM_D; view = true), _cm_span("const double") => _cm_array(7, "double"; view = true)),
        "containers" => Dict{String,Any}("list<$_CM_D>" => _cm_container(8, "range", "std::list<$_CM_D>", 24),
                                         "optional<$_CM_D>" => _cm_container(9, "optional", "std::optional<$_CM_D>", 24)))
    return Dict{String,Any}("functions" => fns, "globals" => Dict{String,Any}(), "struct_definitions" => ss, "record_abi" => abi, "ownership" => own)
end
function _cm_wrapper(meta = _cm_metadata())
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "cm"
    root = "$(escape_string(dir))"
    [link]
    enable_lto = false
    [wrap]
    language = "cpp"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    lib = abspath(first(filter(p -> occursin("libjulia", basename(p)), Base.Libc.Libdl.dllist())))
    res = redirect_stdout(devnull) do
        Base.invokelatest(_CM_W.generate_introspective_module_cpp, cfg, lib, meta, "Cm", _CM_W.create_type_registry(cfg), true)
    end
    return res isa Tuple ? String(first(res)) : String(res)
end

# The generator as it was: one method of `module Wrapper` with `from => to` applied to its
# source, for the length of `f`, and put back.
function _cm_neutered(f, file, edits)
    src = read(joinpath(pkgdir(RepliBuild), "src", "Wrapper", "Cpp", file), String)
    texts = [String(match(Regex("\\nfunction $name\\(.*?\\nend\\n", "s"), src).match) for (name, _) in edits]
    for (t, (name, (from, to))) in zip(texts, edits)
        @assert occursin(from, t) "$name has no `$from`"
        Base.include_string(_CM_W, replace(t, from => to))
    end
    try
        return Base.invokelatest(f)
    finally
        foreach(t -> Base.include_string(_CM_W, t), texts)
    end
end
const _CM_NO_ARRAYS = ["_array_plan_of" => ("number = lkind == 12 ? _complex_julia_type(ltype, lsize) : nothing" => "number = nothing")]
const _CM_NO_SCALARS = ["_complex_param_plan" => ("occursin(\"complex<\", c_type) || return nothing" => "return nothing")]
_cm_before(f) = _cm_neutered(() -> _cm_neutered(f, "GeneratorCpp.jl", _CM_NO_ARRAYS), "ComplexCpp.jl", _CM_NO_SCALARS)

# Every overload of the wrapper as a method that says which one ran, in a module that has
# the types the signatures name, and the conversions the wrapper has where `converts`.
function _cm_methods(code, converts::Bool)
    mod = Module()
    Core.eval(mod, :(const RepliBuild = $RepliBuild))
    Core.eval(mod, :(struct Pt; x::Clonglong; y::Cdouble; end))
    Core.eval(mod, :(struct complex_double; _M_value::ComplexF64; end))
    Core.eval(mod, :(struct complex_float; _M_value::ComplexF32; end))
    Core.eval(mod, :(primitive type Mode <: RepliBuild.OpenEnums.OpenEnum{Cint} 32 end))
    if converts
        for l in split(code, '\n')
            (startswith(l, "Base.convert(::Core.Type{") || startswith(l, "RepliBuild.CxxArrays.twin(")) && Base.include_string(mod, String(l))
        end
    end
    sigs = Dict{String,String}()
    tags = Dict{Method,Symbol}()
    for m in eachmatch(r"- Mangled symbol: `(\w+)`\n\"\"\"\nfunction (\w+)\(([^\n]*)\)(?:::[^\n]+)?\n", code)
        (sym, name, sig) = String.(m.captures)
        for t in eachmatch(r"\b(?:initializer_list|vector|span|list|optional)_\w+", sig)
            n = Symbol(t.match)
            isdefined(mod, n) || Core.eval(mod, :(struct $n; p::Ptr{Cvoid}; n::Csize_t; end))
        end
        f = Core.eval(mod, Meta.parse("$name($sig) = nothing"))
        for d in Base.invokelatest(methods, f)
            get!(tags, d, Symbol(sym))
        end
        sigs[sym] = sig
    end
    return (mod, sigs, tags)
end
function _cm_call(tags, @nospecialize(f), args::Vector{Any})
    T = Tuple{Any[typeof(x) for x in args]...}
    m = try Base.invokelatest(which, f, T) catch; nothing end
    m === nothing || return tags[m]
    return any(d -> Tuple{typeof(f),fieldtypes(T)...} <: d.sig, Base.invokelatest(methods, f)) ? :AMBIGUOUS : :NONE
end
_cm_values(mod) = Base.invokelatest() do
    (S, F, P, E) = (getfield(mod, n) for n in (:complex_double, :complex_float, :Pt, :Mode))
    z = 1.0 + 2.0im
    Pair{String,Any}["ComplexF64" => z, "ComplexF32" => ComplexF32(z), "Complex{Int}" => 1 + 2im, "the struct" => S(z), "the float struct" => F(z),
        "Ref{ComplexF64}" => Ref(z), "Ref{ComplexF32}" => Ref(ComplexF32(z)), "Ref of the struct" => Ref(S(z)), "Ref of the float struct" => Ref(F(z)),
        "Vector{ComplexF64}" => [z], "Vector{ComplexF32}" => [ComplexF32(z)], "Vector{Complex{Int}}" => [1 + 2im], "Vector of the struct" => [S(z)],
        "Vector of the float struct" => [F(z)], "Vector{Cdouble}" => [1.0], "Vector{Int}" => [1], "Vector{Any}" => Any[z], "ComplexF64[]" => ComplexF64[],
        "(ComplexF64,)" => (z,), "(1.0,)" => (1.0,), "()" => (), "2.5" => 2.5, "3" => 3, "Cint(3)" => Cint(3), "true" => true, "Mode" => reinterpret(E, Cint(7)),
        "Pt" => P(1, 2.0), "Ref{Pt}" => Ref(P(1, 2.0)), "nothing" => nothing, "a string" => "abc", "C_NULL" => C_NULL,
        "Ptr to the struct" => Ptr{S}(8), "Ptr{ComplexF64}" => Ptr{ComplexF64}(8)]
end
# Whether a position takes `x`: what its body does with it, asked of the runtime itself.
# `made`: whether the body makes a vector, a list, a view or a container of it there.
function _cm_takes(mod, p::Symbol, x, after::Bool, made::Bool)
    ok(f) = try f(); true catch; false end
    ptr(P) = ok(() -> _CM_JIT.pointer_arg(P, x))
    (S, F, Pt) = (getfield(mod, n) for n in (:complex_double, :complex_float, :Pt))
    ref(T, J, out) = after ? ok(() -> (out ? _CM_A.fixed_out : _CM_A.fixed_arg)(J, Ptr{T}, x)) : ptr(Ptr{T})
    vec(T) = x isa AbstractVector ? made && ok(() -> _CM_A._converted(T, x)) : ptr(Ptr{_CM_JIT.Opaque})
    list(T) = made && (x isa AbstractVector || x isa Tuple) && ok(() -> foreach(e -> _CM_A._element(T, e), x))
    Base.invokelatest() do
        p === :z ? x isa S || (after && x isa Complex) : p === :c ? x isa F || (after && x isa Complex) :
        p === :zr ? ref(S, ComplexF64, false) : p === :cr ? ref(F, ComplexF32, false) : p === :zw ? ref(S, ComplexF64, true) :
        p === :zv || p === :zvw ? vec(S) : p === :cv ? vec(F) : p === :dv ? vec(Cdouble) :
        p === :zs ? x isa AbstractVector && vec(S) : p === :ds ? x isa AbstractVector && vec(Cdouble) :
        p === :zl ? list(ComplexF64) : p === :dl ? list(Cdouble) : p === :zL ? x isa AbstractVector && list(ComplexF64) :
        p === :opt ? made && (x === nothing || x isa ComplexF64) : p === :Cz ? x isa ComplexF64 :
        p === :zp ? ptr(Ptr{S}) : p === :zC ? ptr(Ptr{ComplexF64}) : p === :any ? ptr(Ptr{Cvoid}) : p === :ptr ? ptr(Ptr{Pt}) :
        p === :d ? x isa Cdouble : p === :i ? x isa Integer : p === :pt ? x isa Pt : ok(() -> Cint(x))
    end
end

@testset "Julia's dispatch, before and after" begin
    before_code = _cm_before(_cm_wrapper)
    (before, bsigs, btags) = _cm_methods(before_code, false)
    after_code = _cm_wrapper()
    (after, asigs, atags) = _cm_methods(after_code, true)
    params = Dict(_cm_sym(n, i, ps) => ps for (n, ms) in _CM_SETS for (i, ps) in enumerate(ms))
    @test sort!(collect(keys(asigs))) == sort!(collect(keys(params)))            # no overload is lost
    @test keys(bsigs) == keys(asigs)
    # The refusals written for arguments two overloads share are the same ones: none takes a
    # vector of numbers from the function it reaches (`_container_overlap_stubs`).
    # (A `std::complex` argument beside the shared one takes the number in them too.)
    stubs(code) = Set(replace(m.match, "Union{Base.Complex, complex_double}" => "complex_double") for m in eachmatch(r"\nfunction \w+\(arg1::[^\n]*", code))
    @test !isempty(stubs(before_code)) && stubs(before_code) == stubs(after_code)
    @test !any(s -> occursin("Base.Complex,", s), values(bsigs))
    (vb, va) = (_cm_values(before), _cm_values(after))
    taken = Dict((m, p, made, i) => _cm_takes(mod, p, vs[i].second, m === :after, made)
                 for (m, mod, vs) in ((:before, before, vb), (:after, after, va)), p in keys(_CM_P), made in (false, true), i in eachindex(vb))
    # The positions a body makes something of a Julia value at, by the line that does.
    makes(code) = Dict(String(m.captures[1]) => Set(parse(Int, k.captures[1]) for k in
                       eachmatch(r"_rb_[aolwc]\d+ = RepliBuild\.Cxx(?:Arrays\.(?:array|list)|Views|Containers)[^\n]*\ba(\d+)\)", m.captures[2]))
                       for m in eachmatch(r"- Mangled symbol: `(\w+)`\n\"\"\"\n(function .*?)\nend\n"s, code))
    made = Dict(:before => makes(before_code), :after => makes(after_code))
    table = Dict{Tuple{String,String},Tuple{Symbol,Symbol}}()
    (calls, kept, gained) = (0, 0, 0)
    # (Of two arguments, the kinds the positions of those sets tell apart.)
    paired = [i for i in eachindex(vb) if vb[i].first in ("ComplexF64", "ComplexF32", "Complex{Int}", "the struct", "Ref of the struct", "Vector{ComplexF64}",
              "Vector of the struct", "Vector{Cdouble}", "2.5", "3", "Pt", "Ref{Pt}", "C_NULL")]
    @test length(paired) == 13
    reached(when, s, idx) = haskey(params, String(s)) && all(k -> taken[(when, params[String(s)][k], k in made[when][String(s)], idx[k])], eachindex(idx))
    for (name, members) in _CM_SETS
        arity = length(members[1])
        (fb, fa) = Base.invokelatest(() -> (getfield(before, Symbol(name)), getfield(after, Symbol(name))))
        for idx in Iterators.product(ntuple(_ -> arity == 1 ? eachindex(vb) : paired, arity)...)
            calls += 1
            b = _cm_call(btags, fb, Any[vb[i].second for i in idx])
            a = _cm_call(atags, fa, Any[va[i].second for i in idx])
            what = join((vb[i].first for i in idx), ", ")
            table[(name, what)] = (b, a)
            # A call that reached a function which took what it was given reaches the same one.
            if reached(:before, b, idx)
                kept += 1
                a === b || @test (name, what, b) == (name, what, a)
                reached(:after, a, idx) || @test (name, what, "no longer taken") === nothing
            elseif reached(:after, a, idx)
                gained += 1                                                       # ...and what moved was an error
            end
            # No call is newly left between two, but a null pointer two vectors both take, which
            # the struct in the number's place always was.
            (a === :AMBIGUOUS && b !== :AMBIGUOUS && !(name == "vsecond" && startswith(what, "C_NULL"))) &&
                @test (name, what, b) === (name, what, a)
        end
    end
    n = length(vb)
    @test calls == sum(length(ms[1]) == 1 ? n : length(paired)^length(ms[1]) for (_, ms) in _CM_SETS)
    @info "dispatch: $calls calls, $kept that worked go where they went, $gained that were errors are taken"
    @test kept > 150 && gained > 60
    tag(name, i) = Symbol(only(k for k in keys(params) if startswith(k, "_Z$(length(name))$(name)_$(i)_")))
    # The table a reader of the manual can rely on: (set, argument, before, after); 0 is a MethodError.
    for (name, what, was, to) in (
            ("alone", "ComplexF64", 0, 1), ("alone", "Complex{Int}", 0, 1), ("alone", "the struct", 1, 1), ("alone", "2.5", 0, 0),
            ("aloner", "ComplexF64", 0, 1), ("aloner", "Ref{ComplexF64}", 0, 1), ("aloner", "Ref of the struct", 1, 1), ("aloner", "Ref{ComplexF32}", 0, 0),
            ("zd", "ComplexF64", 0, 1), ("zd", "2.5", 2, 2), ("zi", "3", 2, 2), ("zi", "Complex{Int}", 0, 1),
            ("zc", "ComplexF64", 0, 1), ("zc", "ComplexF32", 0, 2), ("zc", "Complex{Int}", 0, 0), ("zcr", "Ref{ComplexF32}", 0, 2), ("zcd", "ComplexF32", 0, 2),
            ("zC", "ComplexF64", 2, 2), ("zopt", "ComplexF64", 2, 2), ("twins", "ComplexF64", 0, 0), ("mixed", "ComplexF64", 0, 0),
            ("vv", "Vector{ComplexF64}", 0, 1), ("vv", "Vector{ComplexF32}", 0, 2), ("vv", "Vector of the struct", 1, 1),
            ("vd", "Vector{ComplexF64}", 0, 1), ("vd", "Vector{Cdouble}", 2, 2), ("three", "Vector{ComplexF32}", 0, 2), ("three", "Vector{Cdouble}", 3, 3),
            ("vp", "Vector of the struct", 2, 2), ("sd", "Vector{ComplexF64}", 0, 1), ("sd", "Vector{Cdouble}", 2, 2), ("sd", "Vector of the struct", 1, 1),
            ("sp", "Vector of the struct", 2, 2), ("sl", "Vector{ComplexF64}", 2, 2), ("ll", "Vector{ComplexF64}", 1, 1),
            ("second", "ComplexF64, 3", 0, 1), ("crossed", "2.5, ComplexF64", 0, 2), ("other", "ComplexF64, Ref{Pt}", 0, 0),
            ("vany", "Vector{ComplexF64}", 2, 2), ("vL", "Vector{ComplexF64}", 2, 2), ("vL", "Vector of the struct", 1, 1),
            ("vsecond", "Vector{ComplexF64}, ComplexF64", 0, 1), ("vsecond", "Vector{Cdouble}, Complex{Int}", 0, 2))
        at(i) = i == 0 ? :NONE : tag(name, i)
        @test (name, what, table[(name, what)]) == (name, what, (at(was), at(to)))
    end
    # Beside a `double _Complex*`, whose vector goes to the pointer as it did.
    for name in ("vC", "vwC", "sC", "sdC", "lC")
        (b, a) = table[(name, "Vector{ComplexF64}")]
        @test (name, a) == (name, b)
    end
end

@testset "negative check: without the overload rule, a number is left between two" begin
    loose = _cm_neutered(() -> _cm_wrapper(_cm_metadata(; sets = ["zC" => [[:z], [:Cz]], "zc" => [[:z], [:c]]])), "ComplexCpp.jl",
                         ["_complex_overload_positions" => ("how === :any || (get!" => "false && (get!")])
    (mod, _, tags) = _cm_methods(loose, true)
    @test Base.invokelatest(() -> _cm_call(tags, getfield(mod, :zc), Any[1.0 + 2.0im])) === :AMBIGUOUS
    @test _CM_W._complex_overload_positions(_cm_metadata()["functions"], Set{String}(), p -> _CM_W._complex_param_plan(p["c_type"], _cm_metadata()["struct_definitions"], _ -> true),
                                            _ -> false) isa Dict                    # put back
end

@testset "the plans" begin
    ss = _cm_metadata()["struct_definitions"]
    vs = in(("complex_double", "complex_float"))
    plan(e, structs; kw...) = _CM_W._array_plan_of("k", _cm_array(1, e), structs; value_struct = vs, kw...)
    p = plan(_CM_D, ss)
    @test (p.jtype, p.vector, p.numbers, p.given_only) == ("Vector{complex_double}", "AbstractVector{complex_double}", "AbstractVector{Base.ComplexF64}", false)
    @test (plan("double", ss).numbers, plan("double", ss).given_only) == (nothing, false)
    # No struct for the element: what a function is given is Julia's number, and nothing is read into one.
    none = _cm_metadata(; structs = false)["struct_definitions"]
    @test plan(_CM_D, none) isa String
    q = plan(_CM_D, none; given = true)
    @test (q.jtype, q.numbers, q.given_only) == ("Vector{Base.ComplexF64}", nothing, true)
    # A library's own type of the name is its struct alone.
    own = _cm_array(1, _CM_D); own["leaf"]["type"] = "lib::complex<double>"
    r = _CM_W._array_plan_of("k", own, Dict{String,Any}("complex<double>" => _cm_rec("0x10"; scope = "lib")); value_struct = vs, given = true)
    @test (r.jtype, r.numbers) == ("Vector{complex_double}", nothing)
    @test _CM_W._concrete_sig_type("AbstractVector{Base.ComplexF64}") == "AbstractVector{ComplexF64}"

    sets = ["im" => [[:zv]], "grow" => [[:zvw]], "abs" => [[:z]]]
    meta = _cm_metadata(; sets, structs = false)
    push!(meta["functions"], merge(meta["functions"][1], Dict{String,Any}("name" => "copy_of", "mangled" => "_Z7copy_ofi", "demangled" => "copy_of(int)",
        "parameters" => Any[Dict{String,Any}("name" => "n", "c_type" => "int", "julia_type" => "Cint")],
        "return_type" => Dict{String,Any}("c_type" => _cm_vec(_CM_D), "julia_type" => _cm_vec(_CM_D)))))
    text = _cm_wrapper(meta)
    @test occursin("array_arg(Vector{Base.ComplexF64}, ", text) && occursin("array_inout(Vector{Base.ComplexF64}, ", text)
    @test occursin("\nfunction copy_of(n::Integer)\n", text) && !occursin("copy_of_held", text)
    @test !occursin("twin(", text)                                                  # no struct to say it of
end

@testset "the runtime" begin
    mod = Module()
    Core.eval(mod, :(const RepliBuild = $RepliBuild))
    Core.eval(mod, :(struct complex_double; _M_value::ComplexF64; end))
    Core.eval(mod, :(struct array_int_3UL; _M_elems::NTuple{3,Cint}; end))
    structs = Dict{String,Any}("complex<double>" => _cm_rec("0x10"; scope = "std"), _CM_A3 => _cm_rec("0xc"; scope = "std"))
    fixed = Dict{String,Any}(_CM_A3 => Dict{String,Any}("version" => 1, "size" => 12, "counts" => Any[3], "elem" => Dict{String,Any}("size" => 4, "align" => 4, "kind" => 2, "type" => "int")))
    Base.include_string(mod, _CM_W._complex_convert_chunk("\nstruct complex_double\n", structs, _ -> true))
    Base.include_string(mod, _CM_W._fixed_convert_chunk("\nstruct array_int_3UL\n", structs, fixed, _ -> true))
    @test isempty(_CM_W._complex_convert_chunk("\nstruct Other\n", structs, _ -> true))
    Base.invokelatest() do
        (S, A) = (mod.complex_double, mod.array_int_3UL)
        z = 1.0 + 2.0im
        @test convert(S, z) === convert(S, 1 + 2im) === S(z) && convert(ComplexF64, S(z)) === z && convert(Complex{Int}, S(z)) === 1 + 2im
        @test _CM_A.twin(S) === ComplexF64 && _CM_A.twin(A) === NTuple{3,Cint} && _CM_A.twin(Cint) === Cint
        # Julia's own memory where the bytes are the same; anything else converted.
        keep = Any[]
        v = [z]
        @test _CM_A._lower!(keep, Vector{S}, v) == (Ptr{Cvoid}(pointer(v)), 1) && only(keep) === v
        @test _CM_A._lower!(keep, Vector{S}, [1 + 2im])[2] == 1 && last(keep) == [S(z)]
        # One number.
        at(a) = unsafe_load(Ptr{ComplexF64}(a.ptr))
        r = Ref(z)
        @test _CM_A.fixed_value(ComplexF64, 1 + 2im) === z && _CM_A.fixed_value(ComplexF64, S(z)) === S(z)
        a = _CM_A.fixed_arg(ComplexF64, Ptr{S}, 1f0 + 2f0im); @test GC.@preserve(a, at(a)) === z
        @test _CM_A.fixed_arg(ComplexF64, Ptr{S}, r).ptr == _CM_A.fixed_out(ComplexF64, Ptr{S}, r).ptr == Base.unsafe_convert(Ptr{Cvoid}, r)
        @test_throws "Ref{ComplexF64}" _CM_A.fixed_out(ComplexF64, Ptr{S}, z)
        @test_throws "Ref{ComplexF64}" _CM_A.fixed_out(ComplexF64, Ptr{S}, Ref(1f0 + 2f0im))
        # A member: the struct's field takes the tuple or the number, and so do bytes known to be one.
        buf = zeros(UInt8, 16)
        GC.@preserve buf begin
            p = Ptr{Cvoid}(pointer(buf))
            CO = RepliBuild.CxxObjects
            CO.write_member!(_CM_M.Field{A}(), p, (1, 2, 3), Nothing, :dims)
            @test CO.read_member(_CM_M.Field{A}(), p) === A((1, 2, 3))
            CO.write_member!(_CM_M.Field{A}(), p, 4:6, Nothing, :dims)
            @test CO.read_member(_CM_M.Field{A}(), p) === A((4, 5, 6))
            @test_throws "3 values" CO.write_member!(_CM_M.Field{A}(), p, (1, 2), Nothing, :dims)
            @test_throws InexactError CO.write_member!(_CM_M.Field{A}(), p, (1, 2, 2.5), Nothing, :dims)
            @test CO.read_member(_CM_M.Field{A}(), p) === A((4, 5, 6))
            CO.write_member!(_CM_M.Field{S}(), p, 1 + 2im, Nothing, :z)
            @test CO.read_member(_CM_M.Field{S}(), p) === S(z)
            @test_throws "ComplexF64" CO.write_member!(_CM_M.Field{S}(), p, "1", Nothing, :z)
            b = _CM_M.Bytes{NTuple{3,Cint},NTuple{12,UInt8}}()
            CO.write_member!(b, p, (7, 8, 9), Nothing, :dims)
            was = CO.read_member(b, p)
            @test was isa NTuple{12,UInt8} && reinterpret(NTuple{3,Cint}, was) == (7, 8, 9)
            CO.write_member!(b, p, (0, 0, 0), Nothing, :dims); CO.write_member!(b, p, was, Nothing, :dims)
            @test CO.read_member(b, p) === was
        end
    end
end
