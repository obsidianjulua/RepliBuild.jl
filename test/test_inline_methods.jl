# =============================================================================
# Forced inline member functions (2026-11-15)
#
# A member function defined in a class body and called by no translation unit
# of the library has no definition in it: the class DIE declares it, `nm` has
# no symbol, and the wrapper had no binding (Bullet's
# btRigidBody::applyCentralImpulse, setLinearVelocity, getLinearVelocity,
# btCollisionObject::isActive, btTransform::getOrigin; Clipper2's
# Clipper64::AddSubject). The build now takes each one's address in the forced
# unit that already defines the inline constructors
# (Compiler.generate_inline_definitions), so clang emits the definitions.
#
# Toolchain-free: the parser's `methods` rows over the vendored readelf dump
# of test/inline_ctor_test, the member spelling, the declared-minus-defined
# plan over hand-made metadata, the unit's text, and the two readings the
# generator makes of a compile: which rows a diagnostic names, and which
# members the unit's IR only declares. test_inline_methods_live.jl builds
# test/inline_method_test and calls the members through the wrapper.
# =============================================================================

using Test
using RepliBuild

const _IM = RepliBuild.Compiler
const IM_DUMP = read(joinpath(@__DIR__, "fixtures", "inline_ctor.readelf.txt"), String)

@testset "Forced inline member functions" begin

    @testset "the parser records every member function a record declares" begin
        rt, sd, gv, td, ra = _IM.parse_dwarf_dump(IM_DUMP)
        rows(name) = Dict(String(r["symbol"]) => r for r in ra[name]["methods"])
        @test haskey(ra["Priv"], "methods")
        priv = rows("Priv")
        # `make` and `get` follow `public:`; the constructor before it is private.
        @test priv["_ZN2ic4Priv4makeEi"]["accessibility"] == "public"
        @test priv["_ZNK2ic4Priv3getEv"]["accessibility"] == "public"
        @test priv["_ZN2ic4PrivC4Ei"]["accessibility"] == "private"
        @test all(r -> r["virtual"] == false && r["deleted"] == false, values(priv))
        # A virtual member says so: it is emitted with the vtable, never forced.
        abs = rows("Abs")
        @test abs["_ZNK2ic3Abs3getEv"]["virtual"] == true
        @test abs["_ZN2ic3AbsC4Ei"]["virtual"] == false
        # The constructor rows are untouched by the second key.
        @test [r["symbol"] for r in ra["Priv"]["constructors"]] == ["_ZN2ic4PrivC4Ei"]
        @test !haskey(ra["Priv"]["constructors"][1], "virtual")
        # Rows are sorted by symbol: the metadata is stable.
        syms = [String(r["symbol"]) for r in ra["Priv"]["methods"]]
        @test syms == sort(syms)
    end

    @testset "how the unit names a member: the last paren group, the last depth-0 ::" begin
        sp = _IM._method_spelling
        @test sp("btRigidBody::applyCentralImpulse(btVector3 const&)") ==
              (type = "btRigidBody", name = "applyCentralImpulse", parameters = ["btVector3 const&"],
               isconst = false, ref = "", structor = false)
        @test sp("im::Body::getVelocity() const") ==
              (type = "im::Body", name = "getVelocity", parameters = String[], isconst = true, ref = "", structor = false)
        # A nested class and a class template's specialization keep their spelling.
        @test sp("btCollisionWorld::RayResultCallback::hasHit() const").type == "btCollisionWorld::RayResultCallback"
        s = sp("btAlignedObjectArray<btCollisionObject*>::at(int)")
        @test (s.type, s.name, s.parameters) == ("btAlignedObjectArray<btCollisionObject*>", "at", ["int"])
        @test sp("ns::Map<std::pair<int, int>, ns::V>::find(std::pair<int, int> const&) const").type ==
              "ns::Map<std::pair<int, int>, ns::V>"
        # Operators: `operator()`'s own parens are its name, a conversion
        # operator's name holds a type, and `<`/`>` are not template brackets.
        @test (sp("C::operator()(int) const").name, sp("C::operator()(int) const").parameters) == ("operator()", ["int"])
        @test sp("C::operator()()").name == "operator()"
        @test sp("im::Body::operator+=(im::Vec3 const&)").name == "operator+="
        @test sp("C::operator float*() const").name == "operator float*"
        @test (sp("C::operator<(C const&) const").type, sp("C::operator<(C const&) const").name) == ("C", "operator<")
        @test sp("C::operator->()").name == "operator->"
        # A member whose name merely starts with `operator` is an ordinary name.
        @test sp("C::operatorName(int)").name == "operatorName"
        # A function-pointer parameter: the list is the whole last group.
        @test sp("C::each(void (*)(int, void*), void*)").parameters == ["void (*)(int, void*)", "void*"]
        # Constructors and destructors are named as such, for the plan to pass over.
        @test sp("ic::Plain::Plain(int)").structor
        @test sp("ic::Plain::~Plain()").structor
        @test sp("Arr<int>::Arr(int)").structor
        @test !sp("ic::Plain::plain(int)").structor
        # What the unit cannot name. (An ABI tag it can: the tag is no part
        # of the spelling, test_abi_tagged_inline_methods.jl.)
        for bad in ("int im::Body::as<int>() const",              # a member template: a return type
                    "bool ns::C::operator==<int>(int const&) const",
                    "C::f() volatile",
                    "C::log(char const*, ...)",
                    "(anonymous namespace)::C::f(int)",
                    "f(int)::Local::g()",
                    "free_function(int)", "")
            @test (bad, sp(bad)) == (bad, nothing)
        end
    end

    # Hand-made metadata: each record is one way a member is forced or passed over.
    hdr = ["/src/lib/include/lib.h"]
    def(; kw...) = merge(Dict{String,Any}("kind" => "struct", "decl_files" => hdr),
                         Dict{String,Any}(String(k) => v for (k, v) in kw))
    sd = Dict{String,Any}(
        "Body" => def(), "Arr<int>" => def(), "Twice" => def(conflict = true),
        "NoHdr" => def(decl_files = ["/src/lib/src/nohdr.cpp"]),
        "pair<int, int>" => def(toolchain = true), "basic_string<char>" => def(scope = "std::__cxx11"),
        "__enum__E" => Dict{String,Any}("kind" => "enum"))
    row(sym; acc = "public", artificial = false, deleted = false, virt = false) =
        Dict{String,Any}("symbol" => sym, "accessibility" => acc, "artificial" => artificial,
                         "deleted" => deleted, "virtual" => virt)
    ra = Dict{String,Any}(
        "Body" => Dict{String,Any}("methods" => [
            row("_ZN2im4Body11setVelocityERKNS_4Vec3E"),          # forced
            row("_ZNK2im4Body11getVelocityEv"),                   # forced, const
            row("_ZN2im4Body8positionEv"),                        # forced
            row("_ZNK2im4Body8positionEv"),                       # forced, const
            row("_ZN2im4Body11defaultMassEv"),                    # forced (static: one spelling)
            row("_ZN2im4BodypLERKNS_4Vec3E"),                     # forced, an operator
            row("_ZN2im4Body9outOfLineEi"),                       # defined by the library
            row("_ZN2im4BodyC4Ef"),                               # a constructor: the other plan's
            row("_ZN2im4BodyD4Ev"; virt = true),                  # a destructor
            row("_ZNK2im4Body4kindEv"; virt = true),              # virtual: with the vtable
            row("_ZN2im4Body15protectedInlineEv"; acc = "protected"),
            row("_ZN2im4Body13privateInlineEv"; acc = "private"),
            row("_ZN2im4BodyaSERKS0_"; artificial = true),        # implicit operator=
            row("_ZN2im4Body6hiddenEv"),                          # dropped by pattern
            row("_ZNK2im4Body2asIiEET_v"),                        # a member template
            row("_ZN2im4Body6deadedEv"; deleted = true)]),
        "Arr<int>" => Dict{String,Any}("methods" => [row("_ZNK2im3ArrIiE4sizeEv"), row("_ZN2im3ArrIiE2atEi")]),
        "Twice" => Dict{String,Any}("methods" => [row("_ZN2im5Twice1fEv")]),
        "NoHdr" => Dict{String,Any}("methods" => [row("_ZN2im5NoHdr1fEv")]),
        "pair<int, int>" => Dict{String,Any}("methods" => [row("_ZNSt4pairIiiE4swapERS0_")]),
        "basic_string<char>" => Dict{String,Any}("methods" => [row("_ZNKSs4sizeEv")]))
    symbols = [Dict{String,Any}("mangled" => "_ZN2im4Body9outOfLineEi", "demangled" => "im::Body::outOfLine(int)")]

    @testset "declared minus defined: public, non-virtual, nameable" begin
        plan = _IM._inline_method_plan(sd, ra, symbols, ["*hidden*"])
        forced = plan["forced"]
        @test [(f["class"], f["symbol"]) for f in forced] == [
            ("Body", "_ZN2im4Body11setVelocityERKNS_4Vec3E"), ("Body", "_ZNK2im4Body11getVelocityEv"),
            ("Body", "_ZN2im4Body8positionEv"), ("Body", "_ZNK2im4Body8positionEv"),
            ("Body", "_ZN2im4Body11defaultMassEv"), ("Body", "_ZN2im4BodypLERKNS_4Vec3E")]
        by = Dict(f["symbol"] => f for f in forced)
        f = by["_ZN2im4Body11setVelocityERKNS_4Vec3E"]
        @test (f["type"], f["name"], f["parameters"], f["const"], f["headers"]) ==
              ("im::Body", "setVelocity", ["im::Vec3 const&"], false, hdr)
        @test by["_ZNK2im4Body8positionEv"]["const"] == true && by["_ZN2im4Body8positionEv"]["const"] == false
        @test by["_ZN2im4BodypLERKNS_4Vec3E"]["name"] == "operator+="
        # Named: what a recipe or a rebuild could change.
        skipped = Dict(s["symbol"] => s["reason"] for s in plan["skipped"])
        @test skipped == Dict(
            # A class template's members are `[types] templates`' to instantiate.
            "_ZNK2im3ArrIiE4sizeEv" => _IM._TEMPLATE_MEMBER_SKIP,
            "_ZN2im3ArrIiE2atEi" => _IM._TEMPLATE_MEMBER_SKIP,
            "_ZN2im4Body6hiddenEv" => "dropped by [wrap] exclude_symbols",
            "_ZNK2im4Body2asIiEET_v" => "cannot be named in C++ (a member template, or a qualifier the unit does not spell)",
            "_ZN2im5Twice1fEv" => "the name has distinct definitions in this library",
            "_ZN2im5NoHdr1fEv" => "declared in no header the unit can include; if a header the library " *
                                                       "ships declares it too, name that header in [wrap] shim_headers")
        # Silent: the library's own definition, a constructor and a destructor,
        # a virtual, a protected, a private, an implicit and a deleted member,
        # a toolchain record's and a standard-library scope's.
        named = Set(vcat([f["symbol"] for f in forced], collect(keys(skipped))))
        for quiet in ("_ZN2im4Body9outOfLineEi", "_ZN2im4BodyC4Ef", "_ZN2im4BodyD4Ev", "_ZNK2im4Body4kindEv",
                      "_ZN2im4Body15protectedInlineEv", "_ZN2im4Body13privateInlineEv", "_ZN2im4BodyaSERKS0_",
                      "_ZN2im4Body6deadedEv", "_ZNSt4pairIiiE4swapERS0_", "_ZNKSs4sizeEv")
            @test (quiet, quiet in named) == (quiet, false)
        end
        # No demangler: named, not guessed.
        p2 = _IM._inline_method_plan(sd, ra, symbols, String[]; demangle = _ -> nothing)
        @test isempty(p2["forced"])
        @test !isempty(p2["skipped"]) &&
              all(s -> s["reason"] == "the symbol does not demangle on this host", p2["skipped"])
        # Metadata without the key (an older build): nothing planned.
        @test _IM._inline_method_plan(sd, Dict{String,Any}("Body" => Dict{String,Any}()), symbols, String[]) ==
              Dict{String,Any}("forced" => Any[], "skipped" => Any[])
    end

    # A specialization on an enumerator or a `short` demangles with the
    # argument as a cast (`Paint<(eta::Color)1>`). Its members were "cannot
    # be named in C++", and its constructors were counted among them because
    # an unnamed member is no structor. Named now, a member falls under the
    # standing rule (`[types] templates` instantiates a specialization's
    # members), a constructor is the constructor plan's, and only an argument
    # no unit can name keeps a refusal, which says so.
    @testset "a specialization on a cast-spelled argument: the template rule, not a refusal" begin
        s = _IM._method_spelling("eta::Paint<(eta::Color)1>::plus(int) const")
        @test (s.type, s.name, s.parameters, s.isconst, s.structor) ==
              ("eta::Paint<(eta::Color)1>", "plus", ["int"], true, false)
        @test _IM._method_spelling("eta::Notch<(short)-16382>::get() const").type == "eta::Notch<(short)-16382>"
        @test _IM._method_spelling("eta::Holder<eta::Notch<(short)-2>, (eta::Color)2>::get() const").type ==
              "eta::Holder<eta::Notch<(short)-2>, (eta::Color)2>"
        @test _IM._method_spelling("eta::Paint<(eta::Color)1>::Paint(int)").structor
        @test _IM._method_spelling("eta::Gear<(eta::Mode)-3>::~Gear()").structor
        @test _IM._method_spelling("G<loc()::LE, (loc()::LE)1>::get() const") === nothing
        @test _IM._method_spelling("N<(decltype(nullptr))0>::get() const") === nothing

        d2 = Dict{String,Any}("Paint<(eta::Color)1>" => def(), "G<loc()::LE, (loc()::LE)1>" => def())
        r2 = Dict{String,Any}(
            "Paint<(eta::Color)1>" => Dict{String,Any}("methods" => [
                row("_ZNK3eta5PaintILNS_5ColorE1EE3getEv"), row("_ZNK3eta5PaintILNS_5ColorE1EE4plusEi"),
                row("_ZN3eta5PaintILNS_5ColorE1EEC4Ei")]),
            "G<loc()::LE, (loc()::LE)1>" => Dict{String,Any}("methods" => [row("_ZNK1GIZ3locvE2LELS0_1EE3getEv")]))
        p = _IM._inline_method_plan(d2, r2, Any[], String[])
        @test isempty(p["forced"])
        @test Dict(s["symbol"] => s["reason"] for s in p["skipped"]) == Dict(
            "_ZNK3eta5PaintILNS_5ColorE1EE3getEv" => _IM._TEMPLATE_MEMBER_SKIP,
            "_ZNK3eta5PaintILNS_5ColorE1EE4plusEi" => _IM._TEMPLATE_MEMBER_SKIP,
            "_ZNK1GIZ3locvE2LELS0_1EE3getEv" => _IM._LOCAL_TEMPLATE_ARGUMENT_SKIP)
    end

    plan = _IM._inline_method_plan(sd, ra, symbols, ["*hidden*"])
    ctor = Dict{String,Any}("class" => "Body", "symbol" => "_ZN2im4BodyC4Ef", "type" => "im::Body",
                            "parameters" => ["float"], "headers" => hdr)
    text = _IM._inline_ctor_unit_text(hdr, [ctor], plan["forced"])

    @testset "the unit: each member's address through the overload-selecting helper, one row per line" begin
        @test occursin("static constexpr auto m(R (C::*f)(A...)) -> R (C::*)(A...) { return f; }", text)
        @test occursin("static constexpr auto m(R (*f)(A...)) -> R (*)(A...) { return f; }", text)
        @test occursin("static constexpr auto mc(R (C::*f)(A...) const) -> R (C::*)(A...) const { return f; }", text)
        @test occursin("#define RB_FORCE_MEMBER __attribute__((used)) static const auto\n", text)
        @test occursin("\nRB_FORCE_MEMBER replibuild_member_0 = replibuild_force::args<im::Vec3 const&>::m(" *
                       "&im::Body::setVelocity);   // _ZN2im4Body11setVelocityERKNS_4Vec3E\n", text)
        @test occursin("replibuild_force::args<>::mc(&im::Body::position);   // _ZNK2im4Body8positionEv\n", text)
        @test occursin("replibuild_force::args<>::m(&im::Body::position);   // _ZN2im4Body8positionEv\n", text)
        @test occursin("replibuild_force::args<im::Vec3 const&>::m(&im::Body::operator+=);", text)
        @test count("RB_FORCE_MEMBER replibuild_member_", text) == length(plan["forced"]) == 6
        # The constructor part is as it was, and comes first.
        @test occursin("\ntemplate void replibuild_force::ctor<im::Body, float>(void*, float);   // _ZN2im4BodyC4Ef\n", text)
        @test findfirst("replibuild_force::ctor<im::Body", text).start < findfirst("RB_FORCE_MEMBER replibuild_member_0", text).start
        # No member rows: no member preamble, the #105 unit byte for byte.
        only_ctors = _IM._inline_ctor_unit_text(hdr, [ctor])
        @test !occursin("RB_FORCE_MEMBER", only_ctors) && !occursin("struct args", only_ctors)
        @test only_ctors == _IM._inline_ctor_unit_text(hdr, [ctor], Any[])
        # Only members: no constructor instantiation.
        @test !occursin("template void replibuild_force::ctor<", _IM._inline_ctor_unit_text(hdr, Any[], plan["forced"]))
    end

    @testset "a diagnostic is traced to its row by its line" begin
        rows = _IM._unit_row_of_line(text)
        lines = split(text, '\n')
        @test count(v -> v[1] === :ctor, values(rows)) == 1
        @test sort([v[2] for v in values(rows) if v[1] === :method]) == collect(1:6)
        for (ln, (kind, k)) in rows
            want = kind === :ctor ? "_ZN2im4BodyC4Ef" : plan["forced"][k]["symbol"]
            @test endswith(lines[ln], "// $want")
        end
        l_at = findfirst(l -> occursin("&im::Body::defaultMass)", l), lines)
        l_set = findfirst(l -> occursin("&im::Body::setVelocity)", l), lines)
        out = """
        /p/.replibuild_cache/replibuild_ctors_probe.cpp:$(l_set):78: error: no matching function for call to 'm'
        /p/.replibuild_cache/replibuild_ctors_probe.cpp:40:27: note: candidate template ignored: couldn't infer template argument 'R'
        /src/lib/include/lib.h:12:20: error: invalid operands to binary expression ('const V' and 'const V')
        /p/.replibuild_cache/replibuild_ctors_probe.cpp:$(l_at):61: note: in instantiation of member function 'im::Body::defaultMass' requested here
        /usr/include/other.h:3:1: error: something unrelated
        2 errors generated.
        """
        bad = _IM._unit_bad_lines(out, "/p/.replibuild_cache/replibuild_ctors_probe.cpp")
        # An error at a row is that row's; a note at a row belongs to the error
        # printed before it, in the header. Line 40 is the preamble, not a row.
        @test bad[l_set] == "no matching function for call to 'm'"
        @test bad[l_at] == "invalid operands to binary expression ('const V' and 'const V')"
        @test sort(collect(keys(bad))) == sort([l_set, l_at, 40])
        @test get(rows, 40, nothing) === nothing
        @test rows[l_set][1] === :method && rows[l_at][1] === :method
        # Diagnostics of another file name no line of the unit.
        @test isempty(_IM._unit_bad_lines("/src/lib/include/lib.h:12:20: error: x\n", "/p/unit.cpp"))
    end

    # A member whose overload set also holds a member function template: the
    # address of the set deduces no return type ("no matching function for
    # call to 'm'"), so the build marks the row `by_call` and writes it again
    # through a call with arguments of exactly its parameter types.
    @testset "a member beside a member template: named through a call, still one row per line" begin
        rows = Dict{String,Any}[Dict{String,Any}(f) for f in plan["forced"]]
        rows[1]["by_call"] = true
        rows[2]["by_call"] = true
        t2 = _IM._inline_ctor_unit_text(hdr, [ctor], rows)
        @test occursin("template <class R, class C, class... A> struct pick_exact {", t2)
        # The pick helpers follow the member preamble, before any row.
        @test findfirst("struct args {", t2).start < findfirst("struct pick_exact {", t2).start <
              findfirst("replibuild_member_0", t2).start
        r1 = rows[1]
        sel = get(r1, "const", false) == true ? "mc" : "m"
        params = join(String.(r1["parameters"]), ", ")
        obj = (sel == "mc" ? "const " : "") * "::$(r1["type"])&"
        @test occursin("\nnamespace replibuild_force { template <class... Z> constexpr auto pick_member_0(int) " *
                       "RB_PICK_RETURNS(args<Z...>::$sel(&::$(r1["type"])::$(r1["name"]))) template <class... Z> constexpr " *
                       "auto pick_member_0(long) RB_PICK_RETURNS(pick_exact<decltype(pick_val< $obj>().$(r1["name"])(" *
                       "pick_val<Z>()...)), ::$(r1["type"]), Z...>::$sel(&::$(r1["type"])::$(r1["name"]))) } " *
                       "RB_FORCE_MEMBER replibuild_member_0 = replibuild_force::pick_member_0<$params>(0);   // $(r1["symbol"])\n", t2)
        # The other rows are written as they were.
        @test occursin("\nRB_FORCE_MEMBER replibuild_member_2 = replibuild_force::args<", t2)
        @test count("RB_FORCE_MEMBER replibuild_member_", t2) == length(rows)
        # Traced by line like any row, in the same order.
        traced = _IM._unit_row_of_line(t2)
        lines = split(t2, '\n')
        @test sort([v[2] for v in values(traced) if v[1] === :method]) == collect(1:length(rows))
        for (ln, (kind, k)) in traced
            kind === :method && @test endswith(lines[ln], "// $(rows[k]["symbol"])")
        end
        # Without a row so marked, none of it: the unit as it was.
        @test !occursin("pick_exact", text) && !occursin("RB_PICK_RETURNS", text)

        # A row that still does not compile says what is true.
        f = Dict{String,Any}("type" => "ft::Logger", "name" => "put", "parameters" => ["int"], "by_call" => true)
        @test _IM._method_skip_reason(f, "no matching function for call to 'pick_member_3'", "it reaches a function of another type") ==
              "no overload of `ft::Logger::put` that takes exactly (int) can be named by its address " *
              "(a call with arguments of exactly those types: it reaches a function of another type)"
        fc = merge(f, Dict{String,Any}("const" => true))
        @test _IM._method_skip_reason(fc, "no matching function for call to 'pick_member_3'", nothing) ==
              "no overload of `ft::Logger::put` that takes exactly (int) const can be named by its address"
        # Any other error, and any row not named through a call, as before.
        @test _IM._method_skip_reason(f, "no member named 'q'", nothing) == "does not compile: no member named 'q'"
        @test _IM._method_skip_reason(Dict{String,Any}(), "no matching function for call to 'm'", nothing) ==
              "does not compile: no matching function for call to 'm'"
    end

    @testset "the unit's IR says which members have a body" begin
        mktempdir() do dir
            ll = joinpath(dir, "unit.ll")
            write(ll, """
            @_ZL19replibuild_member_0 = internal constant { i64, i64 } { i64 ptrtoint (ptr @_ZN2im4Body11setVelocityERKNS_4Vec3E to i64), i64 0 }, align 8
            define linkonce_odr hidden void @_ZN2im4Body11setVelocityERKNS_4Vec3E(ptr noundef %this, ptr noundef %v) #0 align 2 {
              ret void
            }
            define linkonce_odr dso_local noundef nonnull align 4 dereferenceable(12) ptr @_ZNK2im4Body11getVelocityEv(ptr noundef %this) {
              ret ptr %this
            }
            declare noundef i32 @_ZN2im4Body12declaredOnlyEi(ptr noundef nonnull align 8 dereferenceable(56), i32 noundef) #1
            declare i32 @__gxx_personality_v0(...)
            define weak_odr dso_local void @"_ZN4quot3fooEv"() {
              ret void
            }
            """)
            (defined, declared) = _IM._ir_defined_declared(ll)
            @test defined == Set(["_ZN2im4Body11setVelocityERKNS_4Vec3E", "_ZNK2im4Body11getVelocityEv", "_ZN4quot3fooEv"])
            @test declared == Set(["_ZN2im4Body12declaredOnlyEi", "__gxx_personality_v0"])
        end
    end

    @testset "the generated units' helper records are not the library's" begin
        sd = Dict{String,Any}(
            "ctor_impl<true, ic::Plain, int>" => Dict{String,Any}("scope" => "replibuild_force", "byte_size" => "0x1"),
            "args<int>" => Dict{String,Any}("scope" => "replibuild_force"),
            "Inner" => Dict{String,Any}("scope" => "replibuild_force::detail"),
            "Plain" => Dict{String,Any}("scope" => "ic"),
            "Mine" => Dict{String,Any}("scope" => "replibuild_forceful"),     # a library's own namespace
            "NoScope" => Dict{String,Any}(),
            "__enum__E" => Dict{String,Any}("kind" => "enum"))
        ra = Dict{String,Any}("ctor_impl<true, ic::Plain, int>" => Dict{String,Any}("empty" => true),
                              "Plain" => Dict{String,Any}("empty" => false))
        _IM._drop_force_helper_records!(sd, ra)
        @test sort(collect(keys(sd))) == ["Mine", "NoScope", "Plain", "__enum__E"]
        @test collect(keys(ra)) == ["Plain"]
        # The vendored dump of the constructor fixture was taken before any
        # unit existed; a parse of it loses nothing.
        rt, sd2, gv, td, ra2 = _IM.parse_dwarf_dump(IM_DUMP)
        @test haskey(sd2, "Plain") && haskey(ra2, "Plain")
    end

    @testset "the wrap report names what was forced, by kind" begin
        mplan = Dict{String,Any}(
            "forced" => Any[Dict{String,Any}("class" => "Body", "symbol" => "a", "emitted" => true),
                            Dict{String,Any}("class" => "Body", "symbol" => "b", "emitted" => true)],
            "skipped" => Any[Dict{String,Any}("class" => "Body", "symbol" => "c",
                                              "reason" => _IM._no_body_reason(["/p/body.h"])),
                             # Metadata from before the header was named.
                             Dict{String,Any}("class" => "Old", "symbol" => "o",
                                              "reason" => "declared in its header with no body there"),
                             Dict{String,Any}("class" => "Knob", "symbol" => "k",
                                              "reason" => _IM._no_body_reason(["/p/knob.h", "/p/knob-inl.h"],
                                                                              Set(["/p/knob-inl.h"]),
                                                                              left_out = Dict("/p/knob-inl.h" => "x")))])
        out = mktemp() do path, io
            redirect_stdout(io) do
                RepliBuild.Wrapper._report_inline_constructors(mplan; what = "member function")
            end
            close(io)
            read(path, String)
        end
        @test occursin("wrap: 2 inline member function(s) of 1 class(es) declared in headers and defined by the build's forced unit: Body", out)
        # One group, whatever header each row names: the metadata keeps each.
        @test occursin("wrap: 2 class(es) with an inline member function left undefined, declared in its header with " *
                       "no body there (if another header of the library defines it, name that header, the library's " *
                       "umbrella header, in [wrap] shim_headers; each header is in the metadata's inline_methods): Body, Old", out)
        @test occursin("wrap: 1 class(es) with an inline member function left undefined, declared in its header with " *
                       "no body there, its body in a header the unit leaves out (each header and why is in the " *
                       "metadata's inline_methods): Knob", out)
        @test !occursin("constructor", out)
        # A header's failure is reported as the header's, apart from rows
        # that do not compile themselves.
        hplan = Dict{String,Any}("forced" => Any[], "skipped" => Any[
            Dict{String,Any}("class" => "Wrapper", "symbol" => "w",
                             "reason" => "its header does not compile on its own (wrap_begin.h: x.h:4:1: error: expected '}')"),
            Dict{String,Any}("class" => "Odd", "symbol" => "o", "reason" => "does not compile: no member named 'q'"),
            Dict{String,Any}("class" => "Log", "symbol" => "l1", "reason" =>
                "no overload of `ft::Log::put` that takes exactly (int) can be named by its address"),
            Dict{String,Any}("class" => "Log2", "symbol" => "l2", "reason" =>
                "no overload of `ft::Log2::put` that takes exactly (long) const can be named by its address " *
                "(a call with arguments of exactly those types: it reaches a function of another type)")])
        hout = mktemp() do path, io
            redirect_stdout(io) do
                RepliBuild.Wrapper._report_inline_constructors(hplan)
            end
            close(io)
            read(path, String)
        end
        @test occursin("left undefined, its header does not compile on its own (a fragment", hout)
        @test occursin(r"its header does not compile on its own[^\n]*: Wrapper\n", hout)
        @test occursin(r"does not compile in the unit[^\n]*: Odd\n", hout)
        # Members no address of their stated type names: one group.
        @test occursin("wrap: 2 class(es) with an inline constructor left undefined, no overload of the stated " *
                       "parameters can be named by its address (each member and why is in the metadata's inline_methods): Log, Log2\n", hout)
    end

    @testset "a class's members defined in another header are included after its own" begin
        # yaml-cpp: `YAML::Node` declared in node/node.h, its members defined,
        # inline, in node/impl.h; the DWARF of the library's own units names
        # impl.h on each definition (`member_definition_files`).
        node = Dict{String,Any}("decl_files" => ["/y/node/node.h"],
                                "member_definition_files" => ["/y/node/impl.h"])
        @test _IM._record_unit_headers(node) == ["/y/node/node.h", "/y/node/impl.h"]
        # Without the key: exactly what the declaring headers gave before.
        plain = Dict{String,Any}("decl_files" => ["/p/b.h", "/p/a.hpp", "/p/a.cpp"])
        @test _IM._record_unit_headers(plain) == _IM._inline_ctor_headers_of(plain["decl_files"]) == ["/p/a.hpp", "/p/b.h"]
        @test _IM._record_unit_headers(nothing) == String[]
        # The ownership unit asks the same function.
        @test RepliBuild.OwnershipUnit._record_headers(node, String[]) == ["/y/node/node.h", "/y/node/impl.h"]
        # A record declared only in the templates unit, whose members are also
        # defined in another header: [types] template_headers, then where it
        # is declared, then where its members are defined (2026-12-13).
        tu = "/b/.replibuild_cache/replibuild_templates.cpp"
        both = Dict{String,Any}("decl_files" => [tu, "/y/node/node.h"],
                                "member_definition_files" => ["/y/node/impl.h"])
        @test _IM._record_unit_headers(both, ["yaml-cpp/yaml.h", "<vector>"]) ==
              ["yaml-cpp/yaml.h", "<vector>", "/y/node/node.h", "/y/node/impl.h"]
        @test RepliBuild.OwnershipUnit._record_headers(both, ["yaml-cpp/yaml.h"]) ==
              _IM._record_unit_headers(both, ["yaml-cpp/yaml.h"])
        # template_headers only where the templates unit declares the record.
        @test _IM._record_unit_headers(node, ["yaml-cpp/yaml.h"]) == ["/y/node/node.h", "/y/node/impl.h"]
        # The decl_files form is the entry with no definition files.
        @test _IM._record_unit_headers([tu, "/y/a.h"], ["t.hpp"]) == ["t.hpp", "/y/a.h"]
        # template_headers are never late: only definition-only headers are.
        @test _IM._late_headers(Dict{String,Any}("Both" => both)) == Set(["/y/node/impl.h"])

        # Which files count: a header, not the class's own, not the toolchain's.
        @test _IM._member_definition_headers(
            ["/y/node/impl.h", "/y/src/node.cpp", "/y/node/node.h", "/usr/include/c++/14/bits/basic_string.tcc",
             "/y/node/impl.h"], ["/y/node/node.h"]) == ["/y/node/impl.h"]
        let def = Dict{String,Any}()
            _IM._record_provenance!(def, ["YAML"], ["/y/node/node.h"];
                                    member_definition_files = ["/y/src/node.cpp", "/y/node/node.h"])
            @test !haskey(def, "member_definition_files")          # nothing left: no key
            _IM._record_provenance!(def, ["YAML"], ["/y/node/node.h"];
                                    member_definition_files = ["/y/node/impl.h"])
            @test def["member_definition_files"] == ["/y/node/impl.h"]
        end

        # The include block: sorted as always, a header that only defines
        # members last, where node/impl.h sorts before node/node.h.
        structs = Dict{String,Any}("Node" => node,
                                   "Mark" => Dict{String,Any}("decl_files" => ["/y/mark.h"]),
                                   # A definition header that also declares a record is not late.
                                   "Emitter" => Dict{String,Any}("decl_files" => ["/y/emit.h"],
                                                                 "member_definition_files" => ["/y/mark.h"]))
        late = _IM._late_headers(structs)
        @test late == Set(["/y/node/impl.h"])
        hs = ["/y/node/node.h", "/y/node/impl.h", "/y/mark.h", "/y/emit.h"]
        @test _IM._include_block(["umbrella.h"], hs, late) ==
              ["umbrella.h", "/y/emit.h", "/y/mark.h", "/y/node/node.h", "/y/node/impl.h"]
        @test _IM._include_block(["umbrella.h"], hs, Set{String}()) ==
              unique(vcat(["umbrella.h"], sort(hs)))

        # A late header is judged beside its class's headers.
        rows = [Dict{String,Any}("headers" => ["/y/node/node.h", "/y/node/impl.h"]),
                Dict{String,Any}("headers" => ["/y/mark.h"])]
        @test _IM._header_context("/y/node/impl.h", rows, late) == ["/y/node/node.h"]
        @test _IM._header_context("/y/node/node.h", rows, late) == String[]
        @test _IM._header_context("/y/mark.h", rows, late) == String[]
    end

    # A member declared `&` or `&&` (simdjson's `dom::parser::parse`): its
    # address has a type of its own, which `args` does not take (2026-12-23).
    @testset "a member with a ref-qualifier is forced, by a helper only its unit has" begin
        sp = _IM._method_spelling
        @test (sp("C::f(int) &").ref, sp("C::f(int) &").isconst, sp("C::f(int) &").parameters) == ("&", false, ["int"])
        @test (sp("C::f() const &").ref, sp("C::f() const &").isconst) == ("&", true)
        @test (sp("C::f() const&&").ref, sp("C::f() const&&").isconst) == ("&&", true)
        @test sp("C::operator()(int) &&").name == "operator()"
        # A conversion to a reference has none: a qualifier follows the list.
        @test (sp("C::operator int&() const").name, sp("C::operator int&() const").ref) == ("operator int&", "")
        @test _IM._short_call_demangled("C::f(int, int) const &", sp("C::f(int, int) const &"), 1) == "C::f(int) const&"

        rq = Dict{String,Any}("P" => Dict{String,Any}("methods" => [
            row("_ZNR2rq1P4fillEi"), row("_ZNO2rq1P4fillEi"; deleted = true), row("_ZNKR2rq1P4peekEv"),
            row("_ZNO2rq1P5drainEv"), row("_ZN2rq1P5plainEi")]))
        rsd = Dict{String,Any}("P" => def(scope = "rq"))
        p = _IM._inline_method_plan(rsd, rq, Any[], String[])
        f = Dict(String(r["symbol"]) => r for r in p["forced"])
        @test isempty(p["skipped"]) && length(f) == 4
        @test f["_ZNR2rq1P4fillEi"]["ref"] == "&" && f["_ZNO2rq1P5drainEv"]["ref"] == "&&"
        @test !haskey(f["_ZN2rq1P5plainEi"], "ref")               # other rows are as they were
        text = _IM._inline_ctor_unit_text(["p.h"], Any[], p["forced"])
        @test occursin("replibuild_force::refargs<int>::m(&rq::P::fill);", text)
        @test occursin("replibuild_force::refargs<>::mc(&rq::P::peek);", text)
        @test occursin("replibuild_force::refargs<>::mr(&rq::P::drain);", text)
        @test occursin("replibuild_force::args<int>::m(&rq::P::plain);", text)
        @test !occursin("refargs", _IM._inline_ctor_unit_text(["p.h"], Any[], [f["_ZN2rq1P5plainEi"]]))
        # Named through a call, on an object of the kind the member takes.
        @test occursin("pick_exact_ref<decltype(pick_val< ::rq::P&&>().drain(",
                       _IM._inline_method_line(0, merge(f["_ZNO2rq1P5drainEv"], Dict("by_call" => true))))
        # Its calls with default arguments left out: one row, none on no object.
        d = [r for r in _IM._default_argument_plan(rsd, rq, Any[], String[])["candidates"] if r["symbol"] == "_ZNR2rq1P4fillEi"]
        @test length(d) == 1 && d[1]["ref"] == "&" && d[1]["demangled"] == "rq::P::fill()&"
        @test occursin("replibuild_force::refargs<int>::m(&rq::P::fill), self->fill()", _IM._default_argument_line(d[1]))
        rv = merge(d[1], Dict{String,Any}("ref" => "&&", "const" => true))
        @test occursin("refargs<int>::mcr(&rq::P::fill), static_cast<const rq::P&&>(*self).fill()", _IM._default_argument_line(rv))
    end

    @testset "of two members told apart by `&&`, the wrapper calls the one an object takes" begin
        W = RepliBuild.Wrapper
        fn(sym, name; kw...) = merge(Dict{String,Any}("mangled" => sym, "class" => "rq::P", "name" => name),
                                     Dict{String,Any}(String(k) => v for (k, v) in kw))
        rows = Any[fn("_ZNR2rq1P4takeEv", "take"), fn("_ZNO2rq1P4takeEv", "take"),
                   fn("_ZNKR2rq1P5valueEv", "value"), fn("_ZNO2rq1P5valueEv", "value"),
                   fn("_ZNO2rq1P5drainEv", "drain"), fn("_ZNO2rq1P4takeEi", "take"),
                   fn("_ZN2rq1P5plainEi", "plain")]
        shadowed = W._rvalue_member_shadowed(rows)
        # `drain` has no other, and `take(int)` is another member.
        @test shadowed == Set(["_ZNO2rq1P4takeEv", "_ZNO2rq1P5valueEv"])
    end

    # `[types] templates` lists it, and `template class T;` does not compile.
    @testset "a listed specialization's members are forced one at a time" begin
        tsd = Dict{String,Any}("Num<double>" => def(scope = "pt"), "Other<double>" => def(scope = "pt"))
        tra = Dict{String,Any}("Num<double>" => Dict{String,Any}("methods" => [row("_ZNK2pt3NumIdE3getEv")]),
                               "Other<double>" => Dict{String,Any}("methods" => [row("_ZNK2pt5OtherIdE3getEv")]))
        p = _IM._inline_method_plan(tsd, tra, Any[], String[]; by_member = Set(["Num<double>"]))
        @test [r["symbol"] for r in p["forced"]] == ["_ZNK2pt3NumIdE3getEv"]
        @test [r["symbol"] for r in p["skipped"]] == ["_ZNK2pt5OtherIdE3getEv"]
        @test startswith(p["skipped"][1]["reason"], "a member of a class template's specialization")
    end

    # An amalgamated library: the class is declared in its one source file.
    @testset "a class only a source file declares: asked of the recipe's headers" begin
        src = ["/a/amal.cpp"]
        asd = Dict{String,Any}(
            "Counter" => def(decl_files = src, scope = "amal", byte_size = "4"),
            "Hdr" => def(scope = "amal", byte_size = "4"),
            "NoRows" => def(decl_files = src, scope = "amal", byte_size = "4"),
            "Local" => def(decl_files = src, byte_size = "4"),                       # no scope known
            "Anon" => def(decl_files = src, scope = "(anonymous namespace)", byte_size = "4"))
        ara = Dict{String,Any}(k => Dict{String,Any}("methods" => [row("_Zx")]) for k in ("Counter", "Hdr", "Local", "Anon"))
        @test _IM._umbrella_candidates(asd, ara) == [(key = "Counter", type = "amal::Counter", size = 4)]
        @test _IM._record_unit_headers(asd["Counter"]) == String[]
        adopted = merge(asd["Counter"], Dict{String,Any}("umbrella_headers" => ["amal.h"]))
        @test _IM._record_unit_headers(adopted) == ["amal.h"]
        # A class with a header of its own keeps it.
        @test _IM._record_unit_headers(merge(asd["Hdr"], Dict{String,Any}("umbrella_headers" => ["amal.h"]))) == hdr
    end

    @testset "a member with no body names its header and what to do" begin
        r = _IM._no_body_reason(["/y/node/node.h", "/y/node/impl.h"], Set(["/y/node/impl.h"]))
        @test r == "declared in `/y/node/node.h` with no body there; if another header of the library defines it, " *
                   "name that header (the library's umbrella header) in [wrap] shim_headers"
        @test startswith(_IM._no_body_reason(["/p/w.h"]; nowhere = true),
                         "declared in `/p/w.h` with no body there, and defined nowhere the library loads from; ")
        @test _IM._no_body_reason(String[]) == "declared in its header with no body there; if another header of the " *
                                               "library defines it, name that header (the library's umbrella header) in [wrap] shim_headers"
        # A definition header the unit had to leave out is named instead.
        @test _IM._no_body_reason(["/p/d.h", "/p/d_impl.h"], Set(["/p/d_impl.h"]);
                                  left_out = Dict("/p/d_impl.h" => "it does not compile after its class's header: e")) ==
              "declared in `/p/d.h` with no body there; its body is in `/p/d_impl.h`, which the unit leaves out: " *
              "it does not compile after its class's header: e"
    end
end
