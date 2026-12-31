# =============================================================================
# A smart pointer to a derived class where C++ takes one to its base (2026-12-31)
#
# `f(std::shared_ptr<Base>)` takes a `std::shared_ptr<Derived>` in C++, which makes the
# one it takes. The Hub's concurrencpp gives out only the derived ones and takes the base,
# and every such call was refused. No compiler here: which pairs the build asks about,
# what it does with the compiler's answer, what the runtime does with a function of the
# library (stood in for by this file's), and the wrapper text for made-up metadata.
# test_smart_upcast_live.jl builds a library and calls it.
# =============================================================================

using Test
using RepliBuild
using Libdl

const _SU_OU = RepliBuild.OwnershipUnit
const _SU_CO = RepliBuild.CxxObjects
const _SU_W = RepliBuild.Wrapper

_su_sp(t) = "shared_ptr<up::$t>"
_su_up(t) = "unique_ptr<up::$t, std::default_delete<up::$t> >"
_su_fn(tag, demangled, ret, params; name = tag) = Dict{String,Any}(
    "name" => name, "mangled" => tag, "demangled" => demangled, "is_method" => false, "class" => "", "nounwind" => false,
    "parameters_source" => "dwarf", "return_type_source" => "dwarf",
    "return_type" => Dict{String,Any}("c_type" => ret, "julia_type" => ret == "int" ? "Cint" : "Any", "size" => 4),
    "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j, "position" => i - 1)
                        for (i, (n, c, j)) in enumerate(params)])
_su_rec(bases...) = Dict{String,Any}("kind" => "struct", "byte_size" => "0x10", "scope" => "up", "scopes" => Any["up"],
    "decl_files" => ["/src/up.hpp"], "base_classes" => Any[Dict{String,Any}("type" => b, "offset" => 0, "virtual" => false, "scope" => "up") for b in bases],
    "members" => Any[Dict{String,Any}("name" => "v", "c_type" => "int", "julia_type" => "Cint", "offset" => "0x8", "size" => 4)])
_su_structs() = Dict{String,Any}("Base" => _su_rec(), "Derived" => _su_rec("Base"), "Leaf" => _su_rec("Derived"), "Other" => _su_rec())
_su_abi() = Dict{String,Any}(k => Dict{String,Any}("byte_size" => startswith(k, "shared") ? "0x10" : "0x8", "pass" => "reference", "empty" => false, "scope" => "std")
                             for t in ("Base", "Derived", "Leaf", "Other") for k in (_su_sp(t), _su_up(t)))

@testset "Which conversions the build asks about" begin
    @test _SU_OU.conversion_key("const shared_ptr<up::Base>&") == (_su_sp("Base"), :const_ref)
    @test _SU_OU.conversion_key("shared_ptr<up::Base>") == (_su_sp("Base"), :value)
    @test _SU_OU.conversion_key("shared_ptr<up::Base>&&") == (_su_sp("Base"), :rvalue_ref)
    # One the function may write to, an address, a class, and one that is no smart pointer.
    @test all(c -> _SU_OU.conversion_key(c) === nothing, ("shared_ptr<up::Base>&", "const shared_ptr<up::Base>*", "Base", "weak_ptr<up::Base>",
                                                          "vector<shared_ptr<up::Base>, std::allocator<shared_ptr<up::Base> > >"))
    # Two spellings of one type have one name, and `const` stays part of it.
    @test _SU_OU._conv_name("std::__1::unique_ptr<up::A, std::default_delete<up::A>>") == _SU_OU._conv_name(_su_up("A"))
    @test _SU_OU._conv_name("shared_ptr<const up::A>") == "shared_ptr<const up::A>" != _SU_OU._conv_name(_su_sp("A"))
    @test _SU_OU._conv_name(_su_up("A")) == _SU_CO._type_spelling(_su_up("A"))        # the two ends agree

    plan(fns) = _SU_OU.plan(fns, _su_structs(), _su_abi())
    pairs(p) = Dict(String(w["key"]) => w["sources"] for w in get(p, "conversions", []))
    make(t; c = _su_sp(t), n = "make_$t") = _su_fn(n, "up::$n()", c, [])
    use(t; c = _su_sp(t), d = "std::" * _su_sp(t), n = "use_$t") = _su_fn(n, "up::$n($d)", "int", [("b", c, "Any")])
    # Each target against its own family alone, at any depth.
    p = plan(Any[make("Derived"), make("Leaf"), make("Other"), use("Base")])
    @test pairs(p) == Dict(_su_sp("Base") => [_su_sp("Derived"), _su_sp("Leaf")])
    # Nothing where nothing given out derives, or the function writes through the reference.
    @test isempty(pairs(plan(Any[make("Base"), make("Other"), use("Base")])))
    @test isempty(pairs(plan(Any[make("Derived"), use("Base"; c = "shared_ptr<up::Base>&", d = "std::shared_ptr<up::Base>&")])))
    @test isempty(pairs(plan(Any[make("Base"), use("Derived")])))
    # One the library keeps (behind a reference) is not held; one inside a container is.
    @test isempty(pairs(plan(Any[make("Derived"; c = "const shared_ptr<up::Derived>&"), use("Base")])))
    many = "vector<shared_ptr<up::Derived>, std::allocator<shared_ptr<up::Derived> > >"
    @test pairs(plan(Any[make("Derived"; c = many), use("Base")])) == Dict(_su_sp("Base") => [_su_sp("Derived")])
    # A target only a `const&` names gets a row of its own, which is no type a wrapper holds.
    q = plan(Any[make("Derived"), use("Base"; c = "const shared_ptr<up::Base>&", d = "std::shared_ptr<up::Base> const&")])
    @test pairs(q) == Dict(_su_sp("Base") => [_su_sp("Derived")])
    r = only(c for c in q["candidates"] if get(c, "convert_only", false) == true)
    @test r["expr"] == "std::shared_ptr<up::Base>" && r["key"] == "converted:" * _su_sp("Base") == only(q["conversions"])["row"]
    # A `std::unique_ptr` has no copy to give a `const&`: nothing is asked for it.
    u = plan(Any[make("Derived"; c = _su_up("Derived")), use("Base"; c = "const $(_su_up("Base"))&", d = "std::$(_su_up("Base")) const&")])
    @test isempty(pairs(u)) && !any(c -> haskey(c, "convert_only"), u["candidates"])
    @test pairs(plan(Any[make("Derived"; c = _su_up("Derived")), use("Base"; c = _su_up("Base"), d = "std::" * _su_up("Base"))])) ==
          Dict(_su_up("Base") => [_SU_OU._conv_name(_su_up("Derived"))])
    # Nothing is made a `std::unique_ptr` from what others share.
    @test isempty(pairs(plan(Any[make("Derived"), use("Base"; c = _su_up("Base"), d = "std::" * _su_up("Base"))])))
end

@testset "The rows, and the compiler's answer" begin
    row(id, key; kw...) = Dict{String,Any}("id" => id, "key" => key, "c_type" => key, "ret" => true, "bytes" => 16, "expr" => "std::$key",
                                           "headers" => ["up.hpp"], "from" => "f$id", "rank" => 1, "pointer" => true, (String(k) => v for (k, v) in kw)...)
    rows = Dict{String,Any}[row(0, _su_sp("Derived")), row(1, _su_sp("Base")), row(2, _su_sp("Other"))]
    wanted = Any[Dict{String,Any}("to" => _su_sp("Base"), "key" => _su_sp("Base"), "row" => _su_sp("Base"),
                                  "sources" => [_su_sp("Derived"), _su_sp("Leaf"), _su_sp("Other")])]
    @test _SU_OU.add_conversion_rows!(rows, wanted)
    @test !_SU_OU.add_conversion_rows!(Dict{String,Any}[row(0, _su_sp("Derived"))], wanted)     # the target's row was refused
    added = rows[4:end]
    @test [(r["conv_from"], r["conv_to"], r["id"]) for r in added] ==                            # (no row compiled for Leaf)
          [(_su_sp("Derived"), _su_sp("Base"), 3), (_su_sp("Other"), _su_sp("Base"), 4)]
    @test all(r -> _SU_OU.row_kind(r) === :conversion && _SU_OU.row_helpers(r) == ("conv",), added)
    text = _SU_OU.unit_text(["up.hpp"], rows)
    @test occursin("RB_OWN_CONV_ROW(3, std::shared_ptr<up::Derived>, std::shared_ptr<up::Base>)", text)
    @test sort!(collect(values(_SU_OU.row_of_line(text)))) == 0:4
    @test !occursin("conv_of", _SU_OU.unit_text(["up.hpp"], rows[1:3]))                         # every other unit is what it was
    mktempdir() do dir
        ir = joinpath(dir, "own.ll")
        open(ir, "w") do io
            define(n) = println(io, "define weak_odr dso_local void @$n() #0 comdat {\n  ret void\n}")
            for id in 0:2
                define("_ZN16replibuild_force9own_factsILy$(id)ELy16ELy8ELy7EEEvv")
                define("_ZN16replibuild_force9ptr_factsILy$(id)ELy1EEEvv")
                foreach(k -> define(_SU_OU.helper(k, id)), ("end", "copy", "move", "ptr"))
            end
            for (id, flags) in ((3, 3), (4, 0))
                define("_ZN16replibuild_force10conv_factsILy$(id)ELy1ELy$(flags)EEEvv")
                define(_SU_OU.helper("conv", id))
            end
        end
        p = Dict{String,Any}("rows" => rows, "skipped" => Dict{String,Any}[], "conversions" => wanted)
        _SU_OU.checked!(p, ir)
        m = _SU_OU.metadata(p, _su_structs(), _su_abi())
        e = m["conversions"][_su_sp("Base")]
        @test e["from"] == Any[Dict{String,Any}("type" => _su_sp("Derived"), "symbol" => "replibuild_own_conv_3", "copy" => true, "move" => true)]
        @test (e["version"], e["size"], e["end_symbol"]) == (_SU_OU.CONV_VERSION, 16, "replibuild_own_end_1")
        @test _SU_OU.CONV_VERSION == _SU_CO.CONVERSION_VERSION
        # What the compiler said no to is no conversion, and none of this is a type.
        @test [n["key"] for n in m["not_conversions"]] == ["$(_su_sp("Other"))->$(_su_sp("Base"))"]
        @test sort!(collect(keys(m["types"]))) == sort!([_su_sp(t) for t in ("Base", "Derived", "Other")]) && isempty(m["skipped"])
    end
end

# The stand-ins for a library's functions. A "smart pointer" is the address of its object
# and the address of its count; one to a base points 8 further on.
const _SU_COUNT = zeros(Int, 1)
_su_words(p) = Ptr{UInt}(p)
_su_end(p::Ptr{Cvoid}) = (c = unsafe_load(_su_words(p), 2); c == 0 || (_SU_COUNT[1] -= 1); nothing)
_su_copy(d::Ptr{Cvoid}, s::Ptr{Cvoid}) = (unsafe_copyto!(_su_words(d), _su_words(s), 2); _SU_COUNT[1] += 1; Cint(0))
_su_threw(d::Ptr{Cvoid}, s::Ptr{Cvoid}, take::Cint) = Cint(1)
function _su_conv(d::Ptr{Cvoid}, s::Ptr{Cvoid}, take::Cint)
    unsafe_store!(_su_words(d), unsafe_load(_su_words(s)) + 8)
    unsafe_store!(_su_words(d), unsafe_load(_su_words(s), 2), 2)
    take == 0 ? (_SU_COUNT[1] += 1) : unsafe_store!(_su_words(s), 0, 2)
    return Cint(0)
end
const _SU_T = NTuple{16,UInt8}
function _su_kind(name; copies = true)
    k = _SU_CO.Kind(name, 16, 8, true, copies, true, "e", "c", "m")
    k.ender = @cfunction(_su_end, Cvoid, (Ptr{Cvoid},))
    k.copier = @cfunction(_su_copy, Cint, (Ptr{Cvoid}, Ptr{Cvoid}))
    return k
end
function _su_from!(k, name, copies, moves; threw = false)
    _SU_CO.converts_from!(k, name, "conv", copies, moves)
    k.conversions[end].maker = threw ? @cfunction(_su_threw, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Cint)) :
                                       @cfunction(_su_conv, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Cint))
    return k
end
_su_found(k) = (k.process = _SU_CO._PROCESS[]; k)
function _su_make(k)
    o = _SU_CO.Owned{_SU_T}(k)
    GC.@preserve o (unsafe_store!(_su_words(pointer_from_objref(o)), 0x1000); unsafe_store!(_su_words(pointer_from_objref(o)), 1, 2))
    _SU_COUNT[1] += 1
    return _SU_CO.born!(o)
end
_su_points(p) = unsafe_load(_su_words(p))

@testset "What the call is given" begin
    derived = _su_found(_su_kind(_su_sp("Derived")))
    base = _su_found(_su_from!(_su_from!(_su_from!(_su_kind(_su_sp("Base")), _su_sp("Derived"), true, true), _su_up("Derived"), false, true),
                               _su_sp("Leaf"), true, true; threw = true))
    _SU_COUNT[1] = 0

    @testset "by value: the one C++ makes, which shares the object and is ended" begin
        o = _su_make(derived)
        for x in (o, Ref(o))
            a = _SU_CO.byvalue(_SU_T, base, "unused", x)
            @test a.ptr != pointer_from_objref(o)
            @test GC.@preserve(a, _su_points(a.ptr)) == 0x1008        # at the base's part: never the source's bytes
            @test _SU_COUNT[1] == 2
            _SU_CO.settle!(a)
            @test _SU_COUNT[1] == 1 && _SU_CO.isalive(o)
        end
        # The part of a container names its type as the compiler does.
        named = _su_make(_su_found(_su_kind("std::shared_ptr<up::Derived>")))
        _SU_CO.settle!(_SU_CO.byvalue(_SU_T, base, "unused", named))
        _SU_CO.release!(named)
        # `move(x)`: made of the caller's own, which is spent.
        a = _SU_CO.byvalue(_SU_T, base, "unused", _SU_CO.move(o))
        @test _SU_COUNT[1] == 1 && !_SU_CO.isalive(o)
        _SU_CO.settle!(a)
        @test _SU_COUNT[1] == 0
    end

    @testset "by value: one that cannot be shared is taken" begin
        u = _su_make(_su_found(_su_kind(_su_up("Derived"); copies = false)))
        a = _SU_CO.byvalue(_SU_T, base, "unused", u)
        @test _SU_COUNT[1] == 1 && !_SU_CO.isalive(u)
        _SU_CO.settle!(a)
        @test _SU_COUNT[1] == 0
    end

    @testset "a reference: made where it is another type, else as it came" begin
        o = _su_make(derived)
        own = _su_make(base)
        for x in (own, Ref(own), C_NULL, Ref(own[]), 5)
            c = _SU_CO.converted(_SU_T, base, "unused", x)
            @test c.arg === x && c.temp === nothing
        end
        for x in (o, Ref(o))
            c = _SU_CO.converted(_SU_T, base, "unused", x)
            @test c.arg isa _SU_CO.Owned{_SU_T} && _SU_COUNT[1] == 3
            @test _su_points(_SU_CO.address(c.arg)) == 0x1008
            _SU_CO.settle!(c)
            @test _SU_COUNT[1] == 2 && _SU_CO.isalive(o)
        end
        # C++ takes a `std::unique_ptr` at a reference only when told to.
        u = _su_make(_su_found(_su_kind(_su_up("Derived"); copies = false)))
        e = try _SU_CO.converted(_SU_T, base, "unused", u); nothing catch e; e end
        @test e isa ArgumentError && occursin("std::move", e.msg) && _SU_CO.isalive(u)
        foreach(_SU_CO.release!, (o, own, u))
        @test _SU_COUNT[1] == 0
    end

    @testset "what C++ does not convert is refused as before" begin
        other = _su_make(_su_found(_su_kind(_su_sp("Other"))))
        for x in (other, _SU_CO.move(other))
            e = try _SU_CO.byvalue(_SU_T, base, "unused", x); nothing catch e; e end
            @test e isa ArgumentError && occursin(_su_sp("Other"), e.msg) && occursin(_su_sp("Base"), e.msg)
        end
        @test _SU_CO.converted(_SU_T, base, "unused", other).arg === other          # the position refuses it
        # Making one threw: an error, nothing to end, and the caller's is untouched.
        leaf = _su_make(_su_found(_su_kind(_su_sp("Leaf"))))
        @test_throws "threw a C++ exception" _SU_CO.byvalue(_SU_T, base, "unused", leaf)
        @test_throws "threw a C++ exception" _SU_CO.byvalue(_SU_T, base, "unused", _SU_CO.move(leaf))
        @test _SU_CO.isalive(leaf) && _SU_COUNT[1] == 2
        _SU_CO.release!(leaf)
        @test_throws ArgumentError _SU_CO.byvalue(_SU_T, base, "unused", leaf)      # not an object any more
        @test_throws ArgumentError _SU_CO.converted(_SU_T, base, "unused", leaf)
        _SU_CO.release!(other)
    end
end

const _SU_DIR = mktempdir()
write(joinpath(_SU_DIR, "replibuild.toml"), """
[project]
name = "smartup"
root = "$(escape_string(_SU_DIR))"
[wrap]
language = "cpp"
[cache]
enabled = false
""")
const _SU_REF = ("const $(_su_sp("Base"))&", "Ref{$(_su_sp("Base"))}")
const _SU_OREF = ("const $(_su_sp("Other"))&", "Ref{$(_su_sp("Other"))}")
_su_quiet(f) = (f["is_noexcept"] = f["nounwind"] = true; f)
# `after = false` is the metadata a build before this wrote.
function _su_generate(; after::Bool)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(_SU_DIR, "replibuild.toml"))
    libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    f(tag, name, ps...) = _su_fn(tag, "$name(" * join(("std::" * replace(c, r"^const (.*)&$" => s"\1 const&") for (c, _) in ps), ", ") * ")", "int",
                                 [("a$i", c, j) for (i, (c, j)) in enumerate(ps)]; name)
    entry(id) = Dict{String,Any}("size" => 16, "align" => 8, "ends" => true, "copy" => true, "move" => true,
                                 ("$(k)_symbol" => "replibuild_own_$(k)_$id" for k in ("end", "copy", "move"))...)
    own = Dict{String,Any}("skipped" => Any[], "types" => Dict{String,Any}(_su_sp("Derived") => entry(1), _su_sp("Other") => entry(2)))
    after && (own["conversions"] = Dict{String,Any}(_su_sp("Base") => merge(entry(5), Dict{String,Any}("version" => 1,
        "from" => Any[Dict{String,Any}("type" => _su_sp("Derived"), "symbol" => "replibuild_own_conv_9", "copy" => true, "move" => true)]))))
    meta = Dict{String,Any}("functions" => Any[f("r_base", "ref_base", _SU_REF), _su_quiet(f("q_base", "quiet_base", _SU_REF)),
                                               f("r_other", "ref_other", _SU_OREF),
                                               f("p_base", "pick", _SU_REF), f("p_other", "pick", _SU_OREF)],
        "globals" => Dict{String,Any}(), "struct_definitions" => _su_structs(), "record_abi" => _su_abi(), "ownership" => own)
    res = redirect_stdout(devnull) do
        _SU_W.generate_introspective_module_cpp(cfg, libref, meta, "SmartUp", _SU_W.create_type_registry(cfg), true)
    end
    return String(first(res))
end
# A function's definition in the text, by its symbol.
_su_def(code, tag) = (m = match(Regex("- Mangled symbol: `$tag`\\n\"\"\"\\n(function .*?\\nend)\\n", "s"), code); m === nothing ? "" : String(m.captures[1]))

@testset "The wrapper text" begin
    (old, new) = (_su_generate(after = false), _su_generate(after = true))
    for code in (old, new)
        ex = Meta.parseall(code)
        @test !any(x -> x isa Expr && x.head in (:error, :incomplete), ex.args)
    end
    held = "RepliBuild.CxxObjects.Owned{NTuple{16, UInt8}}"
    line(s) = first(split(s, '\n'))
    for tag in ("r_base", "q_base")
        @test !occursin(held, line(_su_def(old, tag))) && occursin(held, line(_su_def(new, tag)))
        d = _su_def(new, tag)
        @test occursin("RepliBuild.CxxObjects.converted(NTuple{16, UInt8}, _RB_OWN_5, LIBRARY_PATH, a1)", d)
        @test occursin(r"finally RepliBuild\.CxxObjects\.settle!\(_rb_v1\)", d)
        @test !occursin("ccall((", d)                # a `noexcept` one too: one body makes and ends it
    end
    @test occursin("ccall((", _su_def(old, "q_base"))
    @test occursin("converts_from!(_RB_OWN_5, \"$(_su_sp("Derived"))\", \"replibuild_own_conv_9\", true, true)", new)
    @test findfirst("const _RB_OWN_5 ", new)[1] < findfirst("converts_from!(_RB_OWN_5", new)[1]
    # Beside an overload that takes a held smart pointer of the same bytes, the position
    # stays what it was: widened, a call that went to the other would be ambiguous.
    @test all(tag -> _su_def(old, tag) == _su_def(new, tag) != "", ("p_base", "p_other", "r_other"))
    # Metadata of a convention this RepliBuild does not serve is no conversion.
    @test isempty(_SU_W._served_conversions(Dict("ownership" => Dict("conversions" => Dict("k" => Dict("version" => 2, "from" => []))))))
end
