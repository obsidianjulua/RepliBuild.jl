#!/usr/bin/env julia
# test/test_virtual_overrides.jl — a C++ class's virtual functions implemented
# in Julia (docs/updates/JULIA_VIRTUAL_OVERRIDES.md), without a toolchain: the
# plan (`OverrideUnit.plan`: which functions, from which base, which
# constructors), the unit's text and the row each line belongs to, what is read
# off its IR and what that refuses, the wrapper's text, and the life of an
# object at run time, C++ played by this file.
# test_virtual_overrides_live.jl builds, wraps and calls them.

using Test
using Libdl
using RepliBuild

const OU = RepliBuild.OverrideUnit
const OR = RepliBuild.CxxOverrides
const OW = RepliBuild.Wrapper

# Demangled names stand for symbols: the plan reads nothing else off one.
_vo_row(sym; kw...) = merge(Dict{String,Any}("symbol" => sym), Dict{String,Any}(String(k) => v for (k, v) in kw))
_vo_v(sym; pure = false) = _vo_row(sym; virtual = true, pure = pure)
_vo_def(bases...; kw...) = merge(Dict{String,Any}("scope" => "n", "decl_files" => ["/l/n.h"],
    "base_classes" => Any[Dict{String,Any}("type" => b) for b in bases]), Dict{String,Any}(String(k) => v for (k, v) in kw))
_vo_plan(structs, abi; kw...) = OU.plan(structs, abi; demangle = identity, kw...)
_vo_abi(methods...; ctors = Any[]) = Dict{String,Any}("methods" => Any[methods...], "constructors" => ctors)

@testset "The plan" begin
    structs = Dict{String,Any}("Base" => _vo_def(), "Mid" => _vo_def("Base"), "Top" => _vo_def("class Mid"),
                               "Quiet" => _vo_def(), "Src" => _vo_def(; decl_files = ["/l/n.cpp"]),
                               "Twice" => _vo_def(; conflict = true), "exc" => _vo_def(; scope = "std"))
    abi = Dict{String,Any}(
        "Base" => _vo_abi(_vo_v("n::Base::~Base()"), _vo_v("n::Base::f(int)"; pure = true),
                          _vo_v("n::Base::g() const"; pure = true), _vo_v("n::Base::h(n::Base const&)")),
        # An override whose DIE does not say `virtual` is one all the same.
        "Mid" => _vo_abi(_vo_row("n::Mid::f(int)"), _vo_row("n::Mid::plain()"), _vo_v("n::Mid::f(double)")),
        "Top" => _vo_abi(_vo_v("n::Top::g() const");
                         ctors = Any[_vo_row("n::Top::Top(int, char const*)"), _vo_row("n::Top::Top(n::Top const&)"),
                                     _vo_row("n::Top::Top(long)"; deleted = true)]),
        "Quiet" => _vo_abi(_vo_v("n::Quiet::~Quiet()"), _vo_row("n::Quiet::x()")),
        "Src" => _vo_abi(_vo_v("n::Src::f()")), "Twice" => _vo_abi(_vo_v("n::Twice::f()")),
        "exc" => _vo_abi(_vo_v("std::exc::what() const")))
    p = _vo_plan(structs, abi)
    by = Dict(c["class"] => c for c in p["candidates"])
    @test sort!(collect(keys(by))) == ["Base", "Mid", "Top"]
    @test p["version"] == OU.VERSION == OR.CONVENTION
    @test p["skipped"] == [Dict{String,Any}("class" => "Twice", "reason" => "several types of this library share its name")]
    says(c) = [(m["demangled"], m["decl"], m["pure"]) for m in by[c]["methods"]]
    @test says("Base") == [("n::Base::f(int)", "n::Base", true), ("n::Base::g() const", "n::Base", true),
                           ("n::Base::h(n::Base const&)", "n::Base", false)]
    # Each function is the last declaration above the class, which decides
    # whether it is pure and whose version runs when Julia gives none.
    @test says("Top") == [("n::Mid::f(double)", "n::Mid", false), ("n::Mid::f(int)", "n::Mid", false),
                          ("n::Top::g() const", "n::Top", false), ("n::Base::h(n::Base const&)", "n::Base", false)]
    @test by["Top"]["methods"][3]["const"] && by["Top"]["type"] == "n::Top"
    # Every prefix of a constructor's parameters, the call with none always,
    # no copy and no deleted one.
    @test [(f["parameters"], f["omitted"]) for f in by["Top"]["ctors"]] ==
          [(["int", "char const*"], 0), (["int"], 1), (String[], 2)]
    @test [(f["symbol"], f["parameters"]) for f in by["Mid"]["ctors"]] == [("", String[])]
    ids = [f["id"] for c in p["candidates"] for f in c["ctors"]]
    @test allunique(ids)

    # A graph library numbers from its own base and leaves a linked library its classes.
    q = _vo_plan(structs, abi; first_id = 1000, linked = Dict{String,Any}("Base" => 1))
    @test [c["class"] for c in q["candidates"]] == ["Mid", "Top"]
    @test all(>=(1000), [c["id"] for c in q["candidates"]])
    # A dropped symbol: a function that is not pure leaves; a pure one takes the class.
    q = _vo_plan(structs, abi; exclude = ["n::Base::h*"])
    @test all(m -> m["name"] != "h", first(q["candidates"])["methods"])
    q = _vo_plan(structs, abi; exclude = ["n::Base::f*"])
    @test any(s -> s["class"] == "Base" && occursin("exclude_symbols", s["reason"]), q["skipped"])
end

@testset "Two bases of a diamond: the one that overrides, whichever comes first" begin
    structs = Dict{String,Any}("V" => _vo_def(), "A" => _vo_def("V"), "B" => _vo_def("V"), "D" => _vo_def("A", "B"))
    abi = Dict{String,Any}("V" => _vo_abi(_vo_v("n::V::f()"; pure = true)), "A" => _vo_abi(_vo_v("n::A::a()")),
                           "B" => _vo_abi(_vo_v("n::B::f()")), "D" => _vo_abi(_vo_row("n::D::d()")))
    (ms, _, bases) = OU.virtuals("D", structs, abi; demangle = identity)
    @test [(m["demangled"], m["pure"]) for m in ms] == [("n::A::a()", false), ("n::B::f()", false)]
    @test bases == Set(["A", "B", "V"])

    # The smart pointers the library takes to the class or a base of it, by any
    # reference, from a function or a declared member; another deleter is none.
    abi["D"]["constructors"] = Any[_vo_row("n::D::D(std::unique_ptr<n::B, std::default_delete<n::B> >&&)")]
    fns = Any[Dict{String,Any}("mangled" => m) for m in
              ("n::keep(std::shared_ptr<n::V> const&, int)", "n::own(std::unique_ptr<n::V, n::Del>)", "n::far(std::shared_ptr<o::V>)")]
    p = _vo_plan(structs, abi; functions = fns)
    smart(c) = [(s["key"], s["type"], s["pointee"]) for s in only(x for x in p["candidates"] if x["class"] == c)["smart"]]
    sh = ("shared_ptr<n::V>", "std::shared_ptr<n::V>", "n::V")
    un = ("unique_ptr<n::B, std::default_delete<n::B> >", "std::unique_ptr<n::B, std::default_delete<n::B> >", "n::B")
    @test (smart("D"), smart("A"), smart("V")) == ([sh, un], [sh], [sh])
end

const _VO_CLASS() = Dict{String,Any}("id" => 3, "class" => "L", "type" => "n::L", "headers" => ["/l/n.h"], "left" => Any[],
    "methods" => Any[
        Dict{String,Any}("name" => "f", "symbol" => "s1", "demangled" => "n::L::f(int)", "decl" => "n::L",
                         "parameters" => ["int"], "const" => false, "lvalue" => false, "pure" => true),
        Dict{String,Any}("name" => "g", "symbol" => "s2", "demangled" => "n::B::g() const", "decl" => "n::B",
                         "parameters" => String[], "const" => true, "lvalue" => false, "pure" => false)],
    "ctors" => Any[Dict{String,Any}("id" => 7, "symbol" => "_ZN1n1LC4Ei", "parameters" => ["int"], "omitted" => 0)])

@testset "The unit" begin
    c = _VO_CLASS()
    text = OU.unit_text(["/l/n.h"], Any[c])
    lines = split(text, '\n')
    @test occursin("#include \"/l/n.h\"", text)
    # The call is the std::function unit's own, never a copy of it.
    @test occursin(RepliBuild.OwnershipUnit.FN_PREAMBLE, text)
    @test occursin("convention $(OU.VERSION))", OU.PREAMBLE)
    # One line per row, each found again from its line.
    rows = OU.row_of_line(text)
    @test sort!(collect(values(rows))) == sort!([(:class, 3, 0), (:class, 3, 0), (:class, 3, 0), (:method, 3, 0), (:method, 3, 1), (:ctor, 7, 0)])
    line(r) = String(lines[only(k for (k, v) in rows if v == r)])
    f, g = line((:method, 3, 0)), line((:method, 3, 1))
    @test occursin("override {", f) && occursin("S::call(rb_slots[0], ", f)
    @test occursin("over_unset(\"n::L::f is pure virtual", f) && !occursin("return this->", f)
    # Without a Julia function: the version the class inherits, by name.
    @test occursin("if (rb_slots[1].call) return S::call(rb_slots[1]); return this->n::B::g(); }", g)
    @test occursin("auto g() const noexcept(noexcept(this->n::B::g())) -> decltype(this->n::B::g()) override", g)
    @test occursin("n::L* m7(void* slots, void* context, decltype(replibuild_force::over_id<int>()) a0)", line((:ctor, 7, 0)))
    @test count("replibuild_over_end_3(", text) == 1
    # Nothing but the function that makes an object is described to the DWARF.
    @test all(r -> occursin("RB_OVER_ND", line(r)), [(:method, 3, 0), (:method, 3, 1)]) && !occursin("RB_OVER_ND", line((:ctor, 7, 0)))
    # The class's own version, for a function that has one; a smart pointer's
    # maker, with its header, only where a class has one.
    @test !occursin("rb_base_0", text) && occursin("RB_OVER_ND auto rb_base_1() const -> decltype(this->n::B::g()) { return this->n::B::g(); }", g)
    c["methods"][2]["base"] = Dict{String,Any}("id" => 4)
    @test !occursin("<memory>", text)
    c["smart"] = Any[Dict{String,Any}("id" => 0, "key" => "shared_ptr<n::B>", "type" => "std::shared_ptr<n::B>")]
    more = OU.unit_text(["/l/n.h"], Any[c])
    @test occursin("#include <memory>", more)
    l = Dict(v => String(split(more, '\n')[k]) for (k, v) in OU.row_of_line(more))
    @test occursin("auto b4(const n::L* self) -> decltype(static_cast<const dir_3*>(nullptr)->rb_base_1()) { return static_cast<const dir_3*>(self)->rb_base_1(); }", l[(:base, 3, 1)])
    @test occursin("int replibuild_over_smart_3_0(void* d, n::L* p) { return replibuild_force::over_smart<std::shared_ptr<n::B>, n::L, ", l[(:smart, 3, 0)])
    delete!(c, "smart"); delete!(c["methods"][2], "base")
    # What the compiler is asked is in the probe's text alone.
    asks = r"^template void replibuild_force::over_"m
    @test !occursin(asks, text)
    @test count(asks, OU.unit_text(["/l/n.h"], Any[c]; probe = true)) == 3
end

# The code of one position, as the unit states it.
_vo_code(kind, size) = 256kind + size

@testset "What the compiler stated" begin
    ir = tempname()
    fact(k, flags, codes) = "define weak_odr void @_ZN16replibuild_force10over_factsILy3ELy$(k)ELy1ELy$(flags)ENS_8fn_codesIJ" *
                            join("Ly$(x)E" for x in codes) * "EEEEEvv() {"
    int, big = _vo_code(2, 4), _vo_code(12, 0)
    write(ir, fact(0, 1, [0, 0, int, 0][[1, 2, 3, 4]]) * "\n}\n" * fact(1, 0, [int, 0]) * "\n}\n" *
              "define weak_odr void @_ZN16replibuild_force10over_classILy3ELy1EEEvv() {\n}\n")
    (ms, cs) = OU.facts(ir)
    @test ms == Dict((3, 0) => (flags = 1, codes = [0, 0, int, 0]), (3, 1) => (flags = 0, codes = [int, 0]))
    @test cs == Dict(3 => 1)
    c = _VO_CLASS()
    @test OU.carried!(c, ms) === nothing
    @test [(m["ret"], m["args"], m["throws"]) for m in c["methods"]] == [([0, 0], [[int, 0]], true), ([int, 0], [], false)]
    # A signature no C call carries: the function is left to the class...
    c = _VO_CLASS()
    @test OU.carried!(c, Dict((3, 0) => ms[(3, 0)], (3, 1) => (flags = 1, codes = [big, 0]))) === nothing
    @test [m["name"] for m in c["methods"]] == ["f"]
    @test c["left"] == [Dict{String,Any}("function" => "n::B::g() const", "reason" => "it returns a class or union by value")]
    # ...and a pure one is the class's refusal.
    why = OU.carried!(_VO_CLASS(), Dict((3, 0) => (flags = 1, codes = [0, 0, big, 0]), (3, 1) => ms[(3, 1)]))
    @test why == "its pure virtual `n::L::f(int)` cannot be a Julia function: it takes a class or union by value as argument 1"
    # Nothing stated is no call.
    @test occursin("did not state its call", OU.carried!(_VO_CLASS(), Dict{Tuple{Int,Int},Any}()))

    r = OU.refused(Dict{String,Any}("classes" => Any[c], "skipped" => Any[]), "ld: no")
    @test isempty(r["classes"]) && only(r["skipped"])["reason"] == "the library did not build with it: ld: no"
end

@testset "The metadata's rows" begin
    c = _VO_CLASS()
    c["ctors"][1]["shim"] = "_ZN15replibuild_over2m7EPvS0_i"
    c["methods"][2]["base"] = Dict{String,Any}("id" => 0, "shim" => "_ZN15replibuild_over2b0EPKN1n1LE")
    plan = Dict{String,Any}("classes" => Any[c], "brought" => ["_ZN1n1BD2Ev", "_ZTVN1n1BE"])
    symbols = Any[Dict{String,Any}("mangled" => s, "demangled" => s) for s in ("_ZN15replibuild_over2m7EPvS0_i", "_ZN1n1BD2Ev", "_ZN15replibuild_over2b0EPKN1n1LE", "f")]
    globals = Dict{String,Any}("_ZTVN1n1BE" => 1, "x" => 2)
    OU.own!(symbols, globals, plan)
    @test [s["demangled"] for s in symbols] == ["_rb_over_L(void*, void*, int)", "n::L::g_base() const", "f"]
    @test collect(keys(globals)) == ["x"]
    param(n) = Dict{String,Any}("name" => n)
    fns = Any[Dict{String,Any}("mangled" => "_ZN15replibuild_over2m7EPvS0_i", "parameters_source" => "dwarf",
                               "parameters" => Any[param("slots"), param("context"), param("a0")]),
              Dict{String,Any}("mangled" => "_ZN1n1LC1Ei", "parameters" => Any[param("this"), param("size")])]
    OU.identify!(fns, plan)
    @test [p["name"] for p in fns[1]["parameters"]] == ["slots", "context", "size"]
    @test fns[1]["virtual_override"]["class"] == "L"
    # The class's own version is its member; a library function of that name keeps it.
    fns = Any[Dict{String,Any}("mangled" => "_ZN15replibuild_over2b0EPKN1n1LE", "parameters_source" => "dwarf", "parameters" => Any[param("self")])]
    OU.identify!(fns, plan)
    @test (fns[1]["parameters"][1]["name"], fns[1]["has_object_pointer"], fns[1]["virtual_base"]["of"]) == ("this", true, "s2")
    taken = Any[Dict{String,Any}("mangled" => s, "demangled" => d) for (s, d) in (("_ZN15replibuild_over2b0EPKN1n1LE", "x"), ("_Z1", "n::L::g_base()"))]
    @test [s["mangled"] for s in OU.own!(taken, globals, plan)] == ["_Z1"]
    fns = Any[1, 2]
    @test OU.own!(symbols, globals, nothing) === symbols && length(OU.identify!(fns, nothing)) == 2
end

# ── The wrapper ──────────────────────────────────────────────────────────────

function _vo_wrap(; overrides = nothing, version = OU.VERSION)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "vowrap"
    root = "$(escape_string(dir))"
    [wrap]
    language = "cpp"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    fn(name, mangled, params, ret; extra...) = merge(Dict{String,Any}(
        "name" => name, "mangled" => mangled, "demangled" => name, "class" => "",
        "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true,
        "exported" => true, "has_object_pointer" => false, "parameters" => Any[params...], "return_type" => ret),
        Dict{String,Any}(String(k) => v for (k, v) in extra))
    t(c, j, n) = Dict{String,Any}("c_type" => c, "julia_type" => j, "size" => n)
    p(name, c, j) = Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => j)
    functions = Any[fn("use", "_Z3useR1L", [p("l", "L&", "Ref{L}")], t("int", "Cint", 4))]
    member = Any[Dict{String,Any}("name" => "v", "c_type" => "int", "julia_type" => "Cint", "offset" => "0x0", "size" => 4)]
    meta = Dict{String,Any}("functions" => functions, "globals" => Dict{String,Any}(),
        "function_pointer_typedefs" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}(
            "L" => Dict{String,Any}("kind" => "class", "byte_size" => "0x4", "members" => member),
            "D" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x4", "members" => member, "scope" => "n")))
    if overrides !== nothing
        meta["overrides"] = Dict{String,Any}("version" => version, "classes" => overrides,
                                             "skipped" => Any[Dict{String,Any}("class" => "S", "reason" => "it is final")])
        isempty(overrides) ||
            push!(functions, fn("_rb_over_L", "_ZN15replibuild_over2m7EPvS0_", [p("slots", "void*", "Ptr{Cvoid}"), p("context", "void*", "Ptr{Cvoid}")],
                                t("L*", "Ptr{L}", 8); is_noexcept = false, nounwind = false,
                                virtual_override = Dict{String,Any}("class" => "L", "of" => "", "omitted" => 0)))
    end
    libref = abspath(first(filter(x -> occursin("libjulia", basename(x)), Libdl.dllist())))
    said = tempname()
    code = open(said, "w") do io
        redirect_stdout(io) do
            local r
            Test.collect_test_logs() do
                r = OW.generate_introspective_module_cpp(cfg, libref, meta, "VoWrap", OW.create_type_registry(cfg), false)
            end
            r isa AbstractString ? String(r) : String(first(r))
        end
    end
    return (code, read(said, String))
end

@testset "The wrapper's text" begin
    int = [_vo_code(2, 4), 0]
    ref = [_vo_code(11, 8), 0]
    m(name, dm, ret, args, params; pure = false, throws = true) = Dict{String,Any}("name" => name, "symbol" => "s", "demangled" => dm,
        "ret" => ret, "args" => args, "parameters" => params, "pure" => pure, "throws" => throws)
    class(; ends_any = true) = Dict{String,Any}("id" => 3, "class" => "L", "type" => "n::L", "end_symbol" => "replibuild_over_end_3",
        "ends_any" => ends_any, "left" => Any[Dict{String,Any}("function" => "n::L::big()", "reason" => "it returns a class or union by value")],
        "methods" => Any[m("f", "n::L::f(int)", int, [int], ["int"]; pure = true),
                         m("end", "n::L::end(int)", int, [int], ["int"]; throws = false),
                         m("operator()", "n::L::operator()(n::D const&)", int, [ref], ["n::D const&"]),
                         m("far", "n::L::far(o::D const&)", int, [ref], ["o::D const&"])])
    strip_times(s) = replace(s, r"^.*(Generated:|generated_at).*$"m => "")
    (plain, _) = _vo_wrap()
    # Metadata without the key, or with nothing in it, is the wrapper it was.
    @test !occursin("CxxOverrides", plain)
    @test strip_times(first(_vo_wrap(; overrides = Any[]))) == strip_times(plain)

    (code, said) = _vo_wrap(; overrides = Any[class()])
    @test !(Meta.parseall(code).args[end] isa Expr && Meta.parseall(code).args[end].head in (:error, :incomplete))
    @test occursin("function ManagedL(args...; functions...)\n    return RepliBuild.CxxOverrides.make(ManagedL, _RB_OVER_3, _rb_over_L, args, functions)", code)
    @test occursin("# f is `f`; also with `do`", code)
    # One C function per signature, the slot first; a pointer to a class of
    # this module is typed, one to another scope's class of that name is not.
    @test occursin("_rb_over_entry_0(slot::Ptr{Cvoid}, thrown::Ptr{Culonglong}, a1::Int32)::Int32 =", code)
    @test occursin("_rb_over_entry_1(slot::Ptr{Cvoid}, thrown::Ptr{Culonglong}, a1::Ptr{D})::Int32 =", code)
    @test occursin("_rb_over_entry_2(slot::Ptr{Cvoid}, thrown::Ptr{Culonglong}, a1::Ptr{Cvoid})::Int32 =", code)
    @test count("@cfunction(_rb_over_entry_", code) == 3 && !occursin("@cfunction(\$", code)
    @test occursin("Member(:f, \"n::L::f(int)\", true, true, Int32, (Int32,), _rb_over_pointer_0)", code)
    @test occursin("Member(:end_, \"n::L::end(int)\", false, false, ", code)
    @test occursin("Member(:operatorcall, ", code)
    # A function C++ declares noexcept that takes one keeps what it could not throw.
    use = String(match(r"\nfunction use\(.*?\nend"s, code).match)
    @test occursin("_rb_k = RepliBuild.CxxOverrides.NoThrow()\n    return (try GC.@preserve _rb_k ", use)
    @test occursin("finally RepliBuild.CxxOverrides.settle!(_rb_k) end)", use)
    @test occursin("wrap: 1 class(es) have virtual functions Julia can implement (`Managed<X>(args...; name = f)`): ManagedL", said)
    @test occursin("n::L::big() (it returns a class or union by value)", said) && occursin("S (it is final)", said)
    # Where C++ could not delete the library's own object, none is adopted.
    @test !occursin("owns only the objects it makes", code)
    @test occursin("owns only the objects it makes", first(_vo_wrap(; overrides = Any[class(; ends_any = false)])))

    # Another convention is refused by name, and nothing is emitted for it.
    (old, said) = _vo_wrap(; overrides = Any[class()], version = OU.VERSION + 1)
    @test !occursin("CxxOverrides", old)
    @test occursin("L (the library was built by a RepliBuild whose subclass for it follows convention $(OU.VERSION + 1)", said)
    @test OW._override_pointee("n::D const&") == "n::D" && OW._override_pointee("const n::D *") == "n::D"
    @test all(s -> OW._override_pointee(s) === nothing, ("n::D**", "int", "void (*)(int)"))
end

# ── The object, C++ played by this file ──────────────────────────────────────

mutable struct _VOManaged
    handle::Ptr{Int}
    made::Union{Nothing,OR.Object}
    _VOManaged(p, o) = new(p, o)
end
_vo_int(slot::Ptr{Cvoid}, thrown::Ptr{Culonglong}, a::Cint)::Cint = OR.callback(Cint, slot, thrown, a)
_vo_ptr(slot::Ptr{Cvoid}, thrown::Ptr{Culonglong})::Ptr{Int} = OR.callback(Ptr{Int}, slot, thrown)
@enum _VOThree::Int32 _vo_three = 3
_vo_int_p() = @cfunction(_vo_int, Cint, (Ptr{Cvoid}, Ptr{Culonglong}, Cint))
_vo_ptr_p() = @cfunction(_vo_ptr, Ptr{Int}, (Ptr{Cvoid}, Ptr{Culonglong}))

@testset "An object's life" begin
    lib = first(l for l in Libdl.dllist() if occursin("libjulia", basename(l)) &&
                     dlsym(dlopen(l), :jl_breakpoint; throw_error = false) !== nothing)
    member(name, pure, throws) = OR.Member(name, "n::L::$name(int)", pure, throws, Cint, (Cint,), _vo_int_p)
    # `jl_breakpoint` takes a pointer and does nothing: the deleter.
    class = OR.Class("n::L", OR.CONVENTION, "jl_breakpoint", lib,
                     [member(:f, true, true), member(:g, false, true), member(:q, false, false),
                      OR.Member(:p, "n::L::p()", false, true, Ptr{Int}, (), _vo_ptr_p)])
    err = try OR.Class("n::L", OR.CONVENTION + 1, "x", lib, OR.Member[]) catch e; e end
    @test err isa ErrorException && occursin("RepliBuild.build and RepliBuild.wrap again", err.msg)
    slots = Ref(Ptr{NTuple{2,Ptr{Cvoid}}}(C_NULL)); context = Ref(Ptr{UInt}(C_NULL))
    maker(s, c, args...) = (slots[] = s; context[] = c; isempty(args) || error("no such constructor"); Ptr{Int}(64))
    make(args...; fs...) = OR.make(_VOManaged, class, maker, args, fs)
    # C++ calls slot `i`: the result, and the number of a thrown error.
    function call(i, a)
        (fn, holder) = unsafe_load(slots[], i)
        fn == C_NULL && return (:base, 0)
        thrown = Ref{Culonglong}(0)
        r = ccall(fn, Cint, (Ptr{Cvoid}, Ptr{Culonglong}, Cint), holder, thrown, a)
        return (r, thrown[])
    end
    destroy() = unsafe_store!(context[], 1, 3)
    safe = RepliBuild.JITManager.SAFE_CALLS
    before = (OR.MADE[], OR.RELEASED[], safe[])

    x = make(f = a -> 2a)
    @test call(1, 4) == (8, 0) && call(2, 4) == (:base, 0)      # a slot with no function is the class's own
    @test safe[] == before[3] + 1 && RepliBuild.CxxFunctions.counts(x.made) == [(0, 0)]
    # Held by C++'s object alone, through collections.
    GC.gc(); GC.gc()
    @test call(1, 5) == (10, 0)
    @test OR.handle(x) == Ptr{Int}(64) && !OR.gone(x.made)
    destroy()
    @test OR.gone(x.made) && try OR.handle(x) catch e; e isa ArgumentError end
    RepliBuild.CxxFunctions.sweep(); RepliBuild.CxxFunctions.sweep()
    @test all(isnothing, x.made.slots)                          # let go of, though `x` is still here
    @test (OR.MADE[], OR.RELEASED[], safe[]) == before .+ (1, 1, 0)
    @test OR.finish!(x.made, x.handle) === nothing

    # The one pure function, positionally; its own name wins.
    make(a -> a + 1); @test call(1, 1)[1] == 2; destroy()
    # What a function returns: an enumerator's integer, an address, nothing for null.
    make(f = _ -> _vo_three, p = () -> nothing)
    (address, slot) = unsafe_load(slots[], 4)
    @test call(1, 0)[1] == 3
    @test ccall(address, Ptr{Int}, (Ptr{Cvoid}, Ptr{Culonglong}), slot, Ref{Culonglong}(0)) == C_NULL
    destroy()

    # Errors: thrown through C++ under a number, or kept.
    make(f = _ -> error("one"), q = _ -> error("two"))
    (r, id) = call(1, 0)
    @test r == 0 && id != 0
    @test_throws ErrorException("one") RepliBuild.JITManager.throw_cxx("RepliBuild: Julia error #$id, thrown")
    JM = RepliBuild.JITManager
    Threads.atomic_add!(JM.IN_FLIGHT, 1)                        # a thunk call is running...
    @test call(3, 0) == (0, 0) && JM.KEPT[] == 1                # ...and this function is noexcept
    @test call(1, 0) == (0, 0)                                  # nothing of the object runs until it is thrown
    Threads.atomic_sub!(JM.IN_FLIGHT, 1)
    @test_throws ErrorException("two") JM._throw_kept()
    @test JM.KEPT[] == 0 && call(1, 0)[2] != 0
    # A noexcept call that was given the object: kept too.
    Threads.atomic_add!(JM.IN_FLIGHT, 1)
    k = OR.NoThrow()
    @test call(1, 0) == (0, 0) && JM.KEPT[] == 1
    OR.settle!(k); Threads.atomic_sub!(JM.IN_FLIGHT, 1)
    @test_throws ErrorException("one") JM._throw_kept()
    # With no call running nobody can throw it: printed, and called again.
    said = tempname()
    open(io -> redirect_stderr(() -> (@test call(3, 0) == (0, 0)), io), said, "w")
    @test occursin("called as `n::L::q(int)` threw", read(said, String)) && occursin("two", read(said, String))
    @test JM.KEPT[] == 0
    destroy()
    # A pure function not given says so.
    make(); id = call(1, 0)[2]; destroy()
    e = try JM.throw_cxx("RepliBuild: Julia error #$id, thrown") catch e; e end
    @test occursin("`n::L::f(int)`, a pure virtual function, and no Julia function was given for it (`f = f`)", sprint(showerror, e))

    # Refused before anything is made.
    RepliBuild.CxxFunctions.sweep()
    live = RepliBuild.CxxFunctions.alive()
    says(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : sprint(showerror, e) end
    @test occursin("no virtual function `h`", says(() -> make(h = identity)))
    @test occursin("called with (Int32), and the function given for it has no method", says(() -> make(f = () -> 1)))
    @test occursin("is not a function", says(() -> make(f = 3)))
    @test RepliBuild.CxxFunctions.alive() == live
    # A constructor that throws leaves nothing held.
    @test occursin("no such constructor", says(() -> make(1; f = identity)))
    RepliBuild.CxxFunctions.sweep()
    @test RepliBuild.CxxFunctions.alive() == live

    # Given to a smart pointer: `x` is spent, and the pointer is C++'s to end.
    # `jl_breakpoint` makes and ends it, answering nothing of its own.
    x = make(f = identity)
    @test occursin("takes no `std::shared_ptr`", says(() -> OR.shared(x)))
    CX = RepliBuild.CxxObjects
    kind(name) = CX.points_at!(CX.Kind(name, 16, 8, true, true, true, "jl_breakpoint", "jl_breakpoint", "jl_breakpoint"), "n::L", "jl_breakpoint", Int)
    (ks, ku, kn) = kind.(("shared_ptr<n::L>", "unique_ptr<n::L>", "shared_ptr<n::M>"))
    # `jl_is_initialized` ignores its arguments; 1 is "building it threw".
    OR.held_by!(class, ks, "jl_is_initialized", true); OR.held_by!(class, ku, "jl_is_initialized", false)
    @test occursin("cannot be given to a C++ `shared_ptr<n::M>`", says(() -> CX.byvalue(NTuple{16,UInt8}, kn, lib, x)))
    @test occursin("not one with Julia functions", says(() -> CX.byvalue(NTuple{16,UInt8}, ks, lib, _VOManaged(Ptr{Int}(64), nothing))))
    @test x.handle != C_NULL
    @test occursin("C++ has deleted the object", says(() -> CX.byvalue(NTuple{16,UInt8}, ku, lib, x))) && x.handle == C_NULL
    @test occursin("handed over", says(() -> OR.shared(x)))
    destroy()

    # Handed over: the address, and the owning type is done with it.
    x = make(f = identity)
    @test OR.disown!(x) == Ptr{Int}(64) && x.handle == C_NULL
    @test occursin("handed over", says(() -> OR.disown!(x))) && occursin("only such a one", says(() -> OR.disown!(Ref(1))))
    destroy()
    RepliBuild.CxxFunctions.sweep()
    @test safe[] == before[3]
end
