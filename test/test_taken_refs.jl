#!/usr/bin/env julia
# test/test_taken_refs.jl — what a reference takes beside its own class's
# objects: a held smart pointer, as the object it points at, and at a string
# stream's own class a stream that lasts or a Julia `IO` (2026-12-25).
# Toolchain-free: metadata shaped like what clang 23 writes.
#
# `sn_value_ref(sp_make(5))`, for `int sn_value_ref(const SNode&)`, was a
# `MethodError` (the position was `Ref{SNode}`), and so was a stream from
# `std_ostringstream()` at a `const std::ostringstream&`.
#
#   * `_positions_taking_more`: a position takes more only where no overload
#     beside it takes that value, or would be tied with it;
#   * the generator spells the position with it, in the prediction and in the
#     function loop (`_by_address_ctype`, `_stream_param_spelling`);
#   * "Julia's dispatch, before and after": every kind of argument at every
#     overload set, in the module as it was and as it is.
#
# The live calls are devtests' test_taken_refs_live.jl.
#
# Negative checks: make `_positions_taking_more` accept every position and the
# dispatch testset finds calls that became ambiguous or moved; make
# `_smart_ref_wants` return an empty Dict and "a smart pointer reaches the
# reference" fails; make `_string_stream_positions` do so and "a stream reaches
# its own class" fails.

using Test
using Libdl
using RepliBuild

const _TR_W = RepliBuild.Wrapper
const _TR_OU = RepliBuild.OwnershipUnit
const _TR_CO = RepliBuild.CxxObjects
const _TR_CS = RepliBuild.CxxStreams
const _TR_SP(t) = "shared_ptr<tr::$t>"

@testset "where a position may take more" begin
    # (symbol, name, argument types, whether the first is the object)
    sp(rows...) = Dict{String,Any}(m => (name = "f", shift = 0, receiver = recv, types = collect(String, ts)) for (m, ts, recv) in rows)
    w(id, forms...) = (id = id, forms = collect(String, forms))
    ask(s, ws...) = _TR_W._positions_taking_more(s, Dict{Tuple{String,Int},_TR_W._Wanted}(ws...))
    H = "Owned{NTuple{16, UInt8}}"
    want = ("a", 1) => w("T", H)
    ok = Set([("a", 1)])
    beside(t; recv = false) = ask(sp(("a", ["Ref{T}"], false), ("b", [t], recv)), want)
    @test ask(sp(("a", ["Ref{T}"], false)), want) == ok
    # Types that share nothing with the reference or the new value.
    for t in ("Integer", "Ref{U}", "Union{Ptr{U}, Ref{U}, AbstractVector{U}}", "Union{AbstractString, Cstring}", "Owned{NTuple{24, UInt8}}")
        @test beside(t) == ok
    end
    # One that takes the value now, or takes the class's own objects and more
    # (or the same: `T&&`), which widening would tie with.
    for t in ("Any", H, "Union{Function, $H}", "Union{Function,Owned{NTuple{16,UInt8}}}", "Ref{T}",
              "Union{Ptr{T}, Ref{T}, AbstractVector{T}}", "Union{Ref{T}, Ref{D}}", "Ptr{T}")
        @test isempty(beside(t))
    end
    # A narrower method there stays the narrower one.
    @test ask(sp(("a", ["Union{Ref{T}, Ref{D}}"], false), ("b", ["Ref{D}"], false)), want) == ok
    # A member's object.
    @test isempty(beside("Union{Ptr{U}, Ref{U}}"; recv = true))
    # Another number of arguments is another method.
    @test ask(sp(("a", ["Ref{T}"], false), ("b", ["Any", "Any"], false)), want) == ok
    # Two that want the same value for different classes: neither. For the same
    # class: both, or neither where a third is in the way.
    two = sp(("a", ["Ref{T}", "Cint"], false), ("b", ["Ref{U}", "Cint"], false))
    @test isempty(ask(two, want, ("b", 1) => w("U", H)))
    @test ask(two, want, ("b", 1) => w("U", "Owned{NTuple{8, UInt8}}")) == Set([("a", 1), ("b", 1)])
    same = sp(("a", ["Ref{T}", "Cint"], false), ("b", ["Ref{T}", "Cdouble"], false))
    @test ask(same, want, ("b", 1) => w("T", H)) == Set([("a", 1), ("b", 1)])
    @test isempty(ask(same, want, ("b", 1) => w("T", "Other")))            # spelled apart, they could tie
    @test isempty(ask(same, want))
    third = merge(same, sp(("c", ["Any", "Cint"], false)))
    @test isempty(ask(third, want, ("b", 1) => w("T", H)))
    # Places count from the metadata's parameters, after an injected object.
    s = Dict{String,Any}("a" => (name = "f", shift = 1, receiver = true, types = ["Any", "Ref{T}"]))
    @test ask(s, want) == ok
end

@testset "which smart pointers a reference takes" begin
    held = [("NTuple{16, UInt8}", "Tile", ["Shape"]), ("Handle", "Box", String[])]
    forms(c, d = String[]) = _TR_W._smart_ref_forms(held, c, d)
    O = _TR_W._OWNED
    @test forms("Box") == ["$O{Handle}", "Base.RefValue{$O{Handle}}"]
    @test forms("Tile") == forms("Shape") == forms("Named", ["Tile"]) == ["$O{NTuple{16, UInt8}}", "Base.RefValue{$O{NTuple{16, UInt8}}}"]
    @test isempty(forms("Named")) && isempty(forms("Other"))
    a = _TR_W._by_address_ctype
    @test a("Ref{Box}", "const Box&") == "Ref{Box}"
    @test a("Ref{Box}", "const Box&"; smart_forms = forms("Box")) == "Union{Ref{Box}, $O{Handle}, Base.RefValue{$O{Handle}}}"
    @test a("Ref{Box}", "const Box&"; managed_ref = "ManagedBox", smart_forms = ["X"]) == "Union{Ref{Box}, ManagedBox, X}"
    # Strictly spelled for the classes derived from it, a base's reference keeps them.
    @test _TR_W._strict_param_spelling(a("Ref{Shape}", "const Shape&"; smart_forms = ["X"]); derived = t -> t == "Shape" ? ["Tile"] : String[]) ==
          "Union{Ref{Shape}, X, Ref{Tile}}"
end

const _TR_OSS = "basic_ostringstream<char, std::char_traits<char>, std::allocator<char> >"
const _TR_ISS = "basic_istringstream<char, std::char_traits<char>, std::allocator<char> >"
const _TR_OS = "basic_ostream<char, std::char_traits<char> >"
const _TR_IS = "basic_istream<char, std::char_traits<char> >"

function _tr_fn(name, tag, demangled, params; class = "", method = false, op = method)
    return Dict{String,Any}("name" => name, "mangled" => tag, "demangled" => demangled, "class" => class, "is_method" => method,
        "is_vararg" => false, "is_noexcept" => false, "exported" => true, "has_object_pointer" => op,
        "parameters_source" => "dwarf", "return_type_source" => "dwarf",
        "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j, "position" => i - 1)
                            for (i, (n, c, j)) in enumerate(params)],
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint"))
end

@testset "a string stream by its own class" begin
    one(c, d) = _TR_OU.stream_keys(_tr_fn("f", "_Z1f", "f($d)", [("a", c, "Any")]), Dict{String,Any}(), Dict{String,Any}())
    for d in ("std::ostringstream&", "std::__cxx11::$_TR_OSS&", "std::__1::basic_ostringstream<char, std::__1::char_traits<char>, std::__1::allocator<char>>&")
        @test one("$_TR_OSS&", d) == [(1, "std::ostringstream", true)]
    end
    @test one("const $_TR_OSS&", "std::__cxx11::$_TR_OSS const&") == [(1, "std::ostringstream", true)]
    @test one("$_TR_ISS&", "std::__cxx11::$_TR_ISS&") == [(1, "std::istringstream", true)]
    # A library's own, and a wide one: asked, and the compiler says no.
    @test one("$_TR_OSS&", "lk::$_TR_OSS&") == [(1, "lk::$_TR_OSS", true)]
    # One that reads and writes, and `const` on any other: as they were.
    @test one("basic_stringstream<char>&", "std::stringstream&") == [(1, "std::stringstream", false)]
    @test isempty(one("const $_TR_OS&", "std::ostream const&")) && isempty(one("$_TR_OSS*", "std::ostringstream*"))
    @test isempty(one("$_TR_OSS&&", "std::ostringstream&&"))
    # Its row brings the makers', and its C++ only then.
    plan = _TR_OU.plan(Any[_tr_fn("f", "_Z1f", "f(std::__cxx11::$_TR_OSS const&)", [("a", "const $_TR_OSS&", "Any")])], Dict{String,Any}(), Dict{String,Any}())
    @test [c["expr"] for c in plan["candidates"]] == ["std::istream", "std::ostream", "std::ostringstream"]
    text(rows) = _TR_OU.unit_text(String[], rows)
    @test occursin("struct strm<std::ostringstream> :", text(plan["candidates"]))
    @test !occursin("ostringstream>", text(plan["candidates"][1:2]))
end

# ── The generator ────────────────────────────────────────────────────────────

_tr_ref(t; c = true) = (c ? "const $t&" : "$t&", "Ref{$t}")
_tr_ptr(t) = ("const $t*", "Ptr{$t}")
const _TR_SELF = ("const $(_TR_SP("Box"))&", "Ref{$(_TR_SP("Box"))}")
const _TR_CSTR = ("const char*", "Ptr{UInt8}")
const _TR_INT = ("int", "Cint")
const _TR_DBL = ("double", "Cdouble")
_tr_oss(c = "") = ("$c$_TR_OSS&", "Ref{$_TR_OSS}")
_tr_iss(c = "") = ("$c$_TR_ISS&", "Ref{$_TR_ISS}")
_tr_os() = ("$_TR_OS&", "Ref{$_TR_OS}")
_tr_is() = ("$_TR_IS&", "Ref{$_TR_IS}")

# (name, [(tag, parameters)...])
const _TR_SETS = [
    ("alone", [("a_box", [_tr_ref("Box")])]),
    ("num", [("n_box", [_tr_ref("Box"; c = false)]), ("n_int", [_TR_INT])]),
    ("lone", [("l_box", [_tr_ref("Box")]), ("l_lone", [_tr_ref("Lone")])]),
    ("other", [("o_box", [_tr_ref("Box")]), ("o_other", [_tr_ref("Other")])]),
    ("ptr", [("p_ptr", [_tr_ptr("Other")]), ("p_box", [_tr_ref("Box")])]),
    ("own", [("w_ptr", [_tr_ptr("Box")]), ("w_ref", [_tr_ref("Box")])]),
    ("void", [("v_void", [("void*", "Ptr{Cvoid}")]), ("v_box", [_tr_ref("Box")])]),
    ("smart", [("s_smart", [_TR_SELF]), ("s_box", [_tr_ref("Box")])]),
    ("text", [("t_char", [_TR_CSTR]), ("t_box", [_tr_ref("Box")])]),
    ("two", [("d_int", [_tr_ref("Box"), _TR_INT]), ("d_dbl", [_tr_ref("Box"), _TR_DBL])]),
    ("rv", [("r_rv", [("Box&&", "Ref{Box}"), _tr_ptr("Lone")]), ("r_cr", [_tr_ref("Box"), _TR_INT])]),
    ("base", [("b_shape", [_tr_ref("Shape")])]),
    ("bases", [("c_shape", [_tr_ref("Shape")]), ("c_lone", [_tr_ref("Lone")])]),
    ("strict", [("k_shape", [_tr_ref("Shape")]), ("k_named", [_tr_ref("Named")])]),
    ("pair", [("e_bb", [_tr_ref("Box"), _tr_ref("Box")]), ("e_ll", [_tr_ref("Lone"), _tr_ref("Lone")])]),
    # Streams.
    ("put", [("x_put", [_tr_oss()])]),
    ("see", [("x_see", [_tr_oss("const ")])]),
    ("get", [("x_get", [_tr_iss()])]),
    ("out", [("y_os", [_tr_os()]), ("y_oss", [_tr_oss()])]),
    ("which", [("z_oss", [_tr_oss()]), ("z_iss", [_tr_iss()])]),
    ("load", [("m_char", [_TR_CSTR]), ("m_iss", [_tr_iss()])]),
    ("in", [("i_int", [_TR_INT]), ("i_iss", [_tr_iss()])]),
    ("cc", [("q_c", [_tr_oss("const "), _TR_INT]), ("q_m", [_tr_oss(), _TR_DBL])]),
]
_tr_spelled(c) = replace(c, r"\bbasic_(?=[io]s)" => "std::basic_", r"\bshared_ptr" => "std::shared_ptr", r"\b(Box|Other|Lone|Shape|Named)\b(?!>)" => s"tr::\1")
const _TR_FNS = vcat(Any[_tr_fn(name, tag, "$name(" * join((_tr_spelled(c) for (c, _) in ps), ", ") * ")",
                               [("a$i", c, j) for (i, (c, j)) in enumerate(ps)])
                         for (name, members) in _TR_SETS for (tag, ps) in members],
                     # A member beside a static of its name.
                     Any[_tr_fn("get", "h_member", "tr::Box::get() const", [("this", "const Box*", "Ptr{Box}")]; class = "Box", method = true),
                         _tr_fn("get", "h_static", "tr::Box::get(tr::Box const&)", [("b", "const Box&", "Ref{Box}")]; class = "Box", method = true, op = false)])

const _TR_DIR = mktempdir()
write(joinpath(_TR_DIR, "replibuild.toml"), """
[project]
name = "takenrefs"
root = "$(escape_string(_TR_DIR))"
[wrap]
language = "cpp"
[cache]
enabled = false
""")
# With `after = false`, the metadata a build before this change wrote: a smart
# pointer names no pointee, and no string stream is asked about.
function _tr_generate(; after::Bool)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(_TR_DIR, "replibuild.toml"))
    libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    rec(members...; bases = Any[]) = Dict{String,Any}("kind" => "struct", "byte_size" => "0x$(string(4 * (length(members) + length(bases)); base = 16))",
        "scope" => "tr", "scopes" => Any["tr"], "base_classes" => bases,
        "members" => Any[Dict{String,Any}("name" => n, "c_type" => "int", "julia_type" => "Cint", "offset" => "0x$(string(o; base = 16))", "size" => 4)
                         for (n, o) in members])
    base(t, o) = Dict{String,Any}("type" => t, "offset" => o, "virtual" => false, "scope" => "tr")
    own(id, size; pointee = nothing) = merge(Dict{String,Any}("size" => size, "align" => size == 16 ? 8 : 4, "ends" => true, "copy" => true, "move" => true,
            ("$(k)_symbol" => "replibuild_own_$(k)_$id" for k in ("end", "copy", "move"))...),
        (pointee === nothing || !after) ? Dict{String,Any}() :
            Dict{String,Any}("pointee" => Dict{String,Any}("type" => "tr::$pointee", "symbol" => "replibuild_own_ptr_$id", "via" => "operator->")))
    stream(id, name) = name => Dict{String,Any}("version" => 1, "input" => startswith(name, "std::i"), "id" => id, "from" => "f",
        ("$(k)_symbol" => "replibuild_own_strm$(k)_$id" for k in ("new", "base", "data", "clear", "end"))...)
    meta = Dict{String,Any}("functions" => deepcopy(_TR_FNS), "globals" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}("Box" => rec(("v", 0)), "Other" => rec(("w", 0)), "Lone" => rec(("z", 0)),
            "Shape" => rec(("sides", 0)), "Named" => rec(("name", 0)),
            "Tile" => rec(("t", 8); bases = Any[base("Shape", 0), base("Named", 4)])),
        "record_abi" => Dict{String,Any}(merge(
            Dict{String,Any}(_TR_SP(t) => Dict{String,Any}("pass" => "reference", "byte_size" => "0x10", "scope" => "std") for t in ("Box", "Other", "Tile")),
            Dict{String,Any}("Box" => Dict{String,Any}("pass" => "reference", "byte_size" => "0x4", "scope" => "tr")))),
        "ownership" => Dict{String,Any}("skipped" => Any[],
            "types" => Dict{String,Any}(_TR_SP("Box") => own(1, 16; pointee = "Box"), _TR_SP("Other") => own(2, 16; pointee = "Other"),
                                        _TR_SP("Tile") => own(3, 16; pointee = "Tile"), "Box" => own(4, 4)),
            "streams" => Dict{String,Any}(stream(5, "std::istream"), stream(6, "std::ostream"),
                (after ? (stream(7, "std::istringstream"), stream(8, "std::ostringstream")) : ())...)))
    res = redirect_stdout(devnull) do
        _TR_W.generate_introspective_module_cpp(cfg, libref, meta, "TakenRefs", _TR_W.create_type_registry(cfg), true)
    end
    return String(first(res))
end
function _tr_methods(code)
    out = Dict{String,Tuple{String,String}}()
    for m in eachmatch(r"- Mangled symbol: `(\w+)`\n\"\"\"\nfunction (\w+)\(([^\n]*?)\)(?:::[^\n]*)?\n", code)
        get!(out, String(m.captures[1]), (String(m.captures[2]), String(m.captures[3])))
    end
    return out
end

# What a held smart pointer in the sandbox points at: its own first word.
_tr_stored(p::Ptr{Cvoid}) = unsafe_load(Ptr{Ptr{Cvoid}}(p))

@testset "Julia's dispatch, before and after" begin
    (old, new) = (_tr_methods(_tr_generate(after = false)), _tr_methods(_tr_generate(after = true)))
    tags = [String(f["mangled"]) for f in _TR_FNS]
    @test sort(tags) == sort(collect(keys(old))) == sort(collect(keys(new)))
    params = Dict(String(f["mangled"]) => f["parameters"] for f in _TR_FNS)

    # The signatures in a module, each body converting its arguments as the
    # wrapper's does, so that a call an untyped position takes and then refuses
    # is not counted as one that worked.
    PH = [_TR_W._sanitize_cpp_type_name(t) for t in (_TR_SP("Box"), _TR_OSS, _TR_ISS, _TR_OS, _TR_IS)]
    JM = "RepliBuild.JITManager"
    function sandbox(methods)
        mod = Module()
        ev(x) = Core.eval(mod, x)
        ev(:(Base.Experimental.@compiler_options compile=min optimize=0 infer=false))
        ev(:(const RepliBuild = $(RepliBuild)))
        foreach(s -> ev(Meta.parse("struct $s; v::Cint; end")), ("Box", "Other", "Lone", "Shape", "Named"))
        ev(Meta.parse("struct Tile; sides::Cint; name::Cint; t::Cint; end"))
        foreach(s -> ev(Meta.parse("struct $s end")), PH)
        ev(Meta.parse("$JM.base_offset(::Type{Shape}, ::Type{Tile}) = 0"))
        ev(Meta.parse("$JM.base_offset(::Type{Named}, ::Type{Tile}) = 4"))
        # Which classes there are, so that one is refused at another.
        ev(Meta.parse("const _RB_CLASSES = RepliBuild.CxxClasses.Classes()"))
        foreach(s -> ev(Meta.parse("RepliBuild.CxxClasses.class!(_RB_CLASSES, $s, \"tr::$s\")")), ("Box", "Other", "Lone", "Shape", "Named"))
        ev(Meta.parse("RepliBuild.CxxClasses.class!(_RB_CLASSES, Tile, \"tr::Tile\"; bases = ((Shape, 0), (Named, 4)))"))
        foreach((s, n) -> ev(Meta.parse("RepliBuild.CxxClasses.class!(_RB_CLASSES, $s, $(repr(n)); known = false)")), PH,
                (_TR_SP("Box"), _TR_OSS, _TR_ISS, _TR_OS, _TR_IS))
        for tag in tags
            (name, sig) = methods[tag]
            conv = map(params[tag]) do p
                (c, j, n) = (p["c_type"], p["julia_type"], p["name"])
                j in ("Cint", "Cdouble") && return "nothing"
                j == "Ptr{UInt8}" && return "$JM.pointer_arg(Cstring, $n)"
                T = replace(j, r"^(?:Ref|Ptr)\{(.*)\}$" => s"\1")
                T = T == "Cvoid" ? T : _TR_W._sanitize_cpp_type_name(T)
                occursin("stream", c) && return "$n isa Union{IO, AbstractString, AbstractVector{UInt8}, RepliBuild.CxxStreams.Stream} || $JM.pointer_arg(Ptr{$T}, $n)"
                return T in ("Shape", "Named") ? "$JM.pointer_arg($JM.ClassRef{$T}, $n)" : "$JM.pointer_arg(Ptr{$T}, $n)"
            end
            ev(Meta.parse("$name($sig) = ($(join(conv, "; ")); :$tag)"))
        end
        return mod
    end
    # Every way a caller holds an object, by name.
    keep = Any[]
    function values_of(mod)
        T(n) = Base.invokelatest(getfield, mod, Symbol(n))
        function smart(name, P, bases = (); empty = false)
            k = _TR_CO.Kind("shared_ptr<tr::$name>", 16, 8, true, true, true, "e", "c", "m")
            _TR_CO.points_at!(k, "tr::$name", "g", P, bases)
            k.ender = @cfunction(p -> nothing, Cvoid, (Ptr{Cvoid},))
            k.getter = @cfunction(_tr_stored, Ptr{Cvoid}, (Ptr{Cvoid},))
            k.process = _TR_CO._PROCESS[]
            o = _TR_CO.Owned{NTuple{16,UInt8}}(k)
            obj = zeros(UInt8, 16); push!(keep, obj)
            unsafe_store!(Ptr{Ptr{Cvoid}}(pointer_from_objref(o)), empty ? C_NULL : Ptr{Cvoid}(pointer(obj)))
            return _TR_CO.born!(o)
        end
        kb = _TR_CO.Kind("tr::Box", 4, 4, true, true, true, "e", "c", "m")
        kb.ender = @cfunction(p -> nothing, Cvoid, (Ptr{Cvoid},)); kb.process = _TR_CO._PROCESS[]
        held = _TR_CO.born!(_TR_CO.Owned{T(:Box)}(kb))
        out = _TR_CS.OutStream(Ptr{Cvoid}(64), Ptr{Cvoid}(64), _TR_CS.Kind("std::ostream", false, 1, "", "", "", "", "", ""))
        inp = _TR_CS.InStream(Ptr{Cvoid}(64), Ptr{Cvoid}(64), _TR_CS.Kind("std::istream", true, 1, "", "", "", "", "", ""))
        sbox = smart("Box", T(:Box))
        vs = Pair{String,Any}["shared Box" => sbox, "Ref(shared Box)" => Ref(sbox), "empty shared Box" => smart("Box", T(:Box); empty = true),
            "shared Other" => smart("Other", T(:Other)), "shared Tile" => smart("Tile", T(:Tile), (T(:Shape),)),
            "held Box" => held, "Ref(held Box)" => Ref(held)]
        for n in ("Box", "Other", "Lone", "Shape", "Named", "Tile")
            v = n == "Tile" ? T(n)(1, 2, 3) : T(n)(1)
            append!(vs, ["Ref($n)" => Ref(v), "Ptr{$n}" => Ptr{T(n)}(64)])
            n == "Box" && append!(vs, ["$n value" => v, "Vector{$n}" => [v]])
        end
        append!(vs, ["Ptr{$s}" => Ptr{T(s)}(64) for s in PH])
        append!(vs, ["Ptr{Cvoid}" => Ptr{Cvoid}(64), "C_NULL" => C_NULL, "3" => 3, "2.5" => 2.5, "string" => "abc", "symbol" => :abc,
                     "bytes" => UInt8[1], "nothing" => nothing, "Ref(3)" => Ref(3), "OutStream" => out, "InStream" => inp, "IO" => IOBuffer("x")])
        return vs
    end
    function call(mod, name, args)
        f = Base.invokelatest(getfield, mod, Symbol(name))
        try
            return Base.invokelatest(f, args...)
        catch e
            e isa Union{MethodError, ArgumentError} || rethrow()
            e isa MethodError && e.f === f && return occursin("ambiguous", sprint(showerror, e)) ? :AMBIGUOUS : :NONE
            return :REFUSED
        end
    end
    (m_old, m_new) = (sandbox(old), sandbox(new))
    (v_old, v_new) = (values_of(m_old), values_of(m_new))
    @test first.(v_old) == first.(v_new) && allunique(first.(v_old))
    moved = Dict{Tuple{String,Symbol,Symbol},Set{String}}()
    results = Dict{Tuple{String,String},Symbol}()
    compared = 0
    second = findall(in(["shared Box", "shared Other", "held Box", "Ref(Box)", "Ptr{Box}", "Ref(Lone)", "Ptr{Lone}",
                         "Ptr{Cvoid}", "C_NULL", "3", "2.5"]), first.(v_old))
    sets = unique([(new[t][1], length(params[t])) for t in tags])
    for (name, n) in sets
        for idx in Iterators.product(ntuple(i -> i == 1 ? eachindex(v_old) : second, n)...)
            a = call(m_old, name, Any[last(v_old[k]) for k in idx])
            b = call(m_new, name, Any[last(v_new[k]) for k in idx])
            compared += 1
            what = join((first(v_old[k]) for k in idx), ", ")
            results[(name, what)] = b
            a == b || push!(get!(() -> Set{String}(), moved, (name, a, b)), what)
        end
    end
    @test length(second) == 11
    @test compared == sum(length(v_old) * (n == 1 ? 1 : length(second)) for (_, n) in sets) > 2000
    # A call that changed was none: it reaches a function now, or is refused by
    # a message that names what the smart pointer is. Nothing is ambiguous that
    # was not, and nothing reaches another function.
    @test all(k -> k[2] === :NONE && k[3] !== :AMBIGUOUS, keys(moved))
    if !all(k -> k[2] === :NONE && k[3] !== :AMBIGUOUS, keys(moved))
        foreach(kv -> println(kv), sort!(collect(moved); by = string))
    end
    @testset "a smart pointer reaches the reference" begin
        to(name, tag) = get(moved, (name, :NONE, tag), Set{String}())
        B = Set(["shared Box", "Ref(shared Box)"])
        for (name, tag) in (("alone", :a_box), ("num", :n_box), ("lone", :l_box))
            @test (name, to(name, tag)) == (name, B)
            @test (name, to(name, :REFUSED)) == (name, Set(["empty shared Box", "shared Other", "shared Tile"]))
        end
        @test to("two", :d_int) == Set("$b, 3" for b in B) && to("two", :d_dbl) == Set("$b, 2.5" for b in B)
        # A base of what it points at: untyped alone, spelled beside another.
        @test results[("base", "shared Tile")] === :b_shape
        @test results[("bases", "shared Tile")] === :c_shape
        @test "shared Box, shared Box" in to("pair", :e_bb) && "shared Box, held Box" in to("pair", :e_bb) && "Ref(Box), shared Box" in to("pair", :e_bb)
    end
    @testset "where another overload has it, nothing moves" begin
        for name in ("other", "ptr", "own", "void", "smart", "text", "strict", "Box_get", "out", "load")
            @test (name, [k for k in keys(moved) if k[1] == name]) == (name, [])
        end
        # ...and every value of the reference's own class still gets there.
        @test results[("smart", "shared Box")] === :s_smart && results[("own", "shared Box")] === :w_ptr
        @test results[("Box_get", "shared Box")] === :h_member
        @test results[("rv", "Ptr{Box}, 3")] === :r_cr && results[("rv", "Ptr{Box}, Ptr{Lone}")] === :r_rv
        @test !any(k -> k[1] == "rv", keys(moved))
        @test results[("out", "IO")] === results[("out", "OutStream")] === :y_os
    end
    @testset "a stream reaches its own class" begin
        to(name, tag) = get(moved, (name, :NONE, tag), Set{String}())
        @test to("put", :x_put) == Set(["OutStream", "IO"]) && to("see", :x_see) == Set(["OutStream"])
        @test to("get", :x_get) == Set(["InStream", "IO", "string", "bytes"]) == to("in", :i_iss)
        # One reads and one writes: the stream says which, and an IO is still neither's.
        @test to("which", :z_oss) == Set(["OutStream"]) && to("which", :z_iss) == Set(["InStream"])
        # The two of one class are spelled alike: neither takes an IO.
        @test to("cc", :q_c) == Set(["OutStream, 3"]) && to("cc", :q_m) == Set(["OutStream, 2.5"])
    end
end

@testset "the wrapper's text" begin
    timeless(c) = replace(c, r"^# Generated:.*$"m => "", r"\"generated_at\" => .*" => "")
    (was, now) = (_tr_generate(after = false), _tr_generate(after = true))
    # The metadata of an earlier build: every position as it was.
    @test _tr_methods(was)["a_box"][2] == "a1::Union{Ref{Box}, $(_TR_W._OWNED){Box}, Base.RefValue{$(_TR_W._OWNED){Box}}}"
    @test _tr_methods(was)["x_put"][2] == "a1::Ref{$(_TR_W._sanitize_cpp_type_name(_TR_OSS))}"
    @test occursin("RepliBuild.CxxStreams.stream_arg(_RB_STREAM_8, ", now) && occursin("RepliBuild.CxxStreams.lasting_arg(_RB_STREAM_8, ", now)
    @test timeless(now) == timeless(_tr_generate(after = true))                 # no Dict order in it
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(now).args)
end

@testset "a stream is given as the type the function takes" begin
    kind(name, input) = (k = _TR_CS.Kind(name, input, 1, "", "", "", "", "", ""); k.process = _TR_CO._PROCESS[];
                         k.base = @cfunction(p -> p + 8, Ptr{Cvoid}, (Ptr{Cvoid},)); k)
    base, own = kind("std::ostream", false), kind("std::ostringstream", false)
    s = _TR_CS.OutStream(Ptr{Cvoid}(64), Ptr{Cvoid}(80), base)
    P = Ptr{RepliBuild.JITManager.Declared{Symbol(_TR_OSS)}}
    @test _TR_CS.stream_arg(base, P, s).ptr == Ptr{Cvoid}(80)      # the part it was made for
    @test _TR_CS.stream_arg(own, P, s).ptr == Ptr{Cvoid}(72)       # what the compiled function gives
    @test _TR_CS.lasting_arg(own, P, s).ptr == Ptr{Cvoid}(72)
    @test _TR_CS.lasting_arg(own, P, Ptr{Cvoid}(8)).ptr == Ptr{Cvoid}(8)
    @test_throws MethodError _TR_CS.lasting_arg(own, P, IOBuffer())
    @test_throws ArgumentError _TR_CS.stream_arg(kind("std::istringstream", true), P, s)
    ended = _TR_CS.OutStream(C_NULL, Ptr{Cvoid}(80), base)
    @test_throws ArgumentError _TR_CS.stream_arg(own, P, ended)
    # A plain call's typed pointer: the stream's classes, and no bytes.
    @test Base.unsafe_convert(Ptr{Cvoid}, s) == Ptr{Cvoid}(80)
    @test_throws MethodError Base.unsafe_convert(Ptr{UInt8}, s)
end
