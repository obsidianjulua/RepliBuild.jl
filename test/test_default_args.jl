# =============================================================================
# C++ default arguments (2026-11-15)
#
# A default argument exists only in the header: the mangled name spells every
# parameter and clang writes no DW_AT_default_value. So
# btDefaultMotionState(start) had to be called with its second transform
# spelled out, and btHingeConstraint::setLimit(lo, hi) with all five
# arguments. The forced unit now asks the compiler: one function in namespace
# replibuild_default per call that leaves trailing arguments out; a call the
# header has no defaults for is a compile error on its row and is dropped
# (Compiler._default_argument_plan, generate_inline_definitions).
#
# Toolchain-free: the candidate rows over hand-made metadata, each row's line
# in the unit, the row tracing, and the identity a surviving function takes
# in the metadata. test_default_args_live.jl builds test/default_arg_test.
# =============================================================================

using Test
using RepliBuild

const _DA = RepliBuild.Compiler

@testset "C++ default arguments" begin
    hdr = ["/src/lib/include/lib.h"]
    def(; kw...) = merge(Dict{String,Any}("kind" => "struct", "decl_files" => hdr),
                         Dict{String,Any}(String(k) => v for (k, v) in kw))
    row(sym; acc = "public", artificial = false, deleted = false, virt = false) =
        Dict{String,Any}("symbol" => sym, "accessibility" => acc, "artificial" => artificial,
                         "deleted" => deleted, "virtual" => virt)
    sd = Dict{String,Any}("Hinge" => def(), "Arr<int>" => def(), "Twice" => def(conflict = true),
                          "NoHdr" => def(decl_files = ["/src/lib/src/x.cpp"]), "pair<int, int>" => def(toolchain = true))
    ra = Dict{String,Any}(
        "Hinge" => Dict{String,Any}("methods" => [
            row("_ZN2da5HingeC4ERKNS_3VecES3_"),          # Hinge(Vec const&, Vec const&)
            row("_ZN2da5Hinge8setLimitEfffff"),           # setLimit(float ×5)
            row("_ZNK2da5Hinge5countEii"),                # count(int, int) const
            row("_ZNK2da5Hinge5countEi"),                 # count(int) const: the short call's owner
            row("_ZNK2da5Hinge2loEv"),                    # no parameters
            row("_ZN2da5Hinge4protEii"; acc = "protected"),
            row("_ZN2da5HingeD4Ev"),                      # a destructor
            row("_ZN2da5HingepLERKNS_3VecE"),             # an operator
            row("_ZN2da5HingeC4ERKS0_"; artificial = true),
            row("_ZN2da5Hinge4goneEi"; deleted = true),
            row("_ZN2da5Hinge6hiddenEi")]),               # dropped by pattern
        "Arr<int>" => Dict{String,Any}("methods" => [row("_ZN2da3ArrIiE6resizeEii")]),
        "Twice" => Dict{String,Any}("methods" => [row("_ZN2da5Twice1fEii")]),
        "NoHdr" => Dict{String,Any}("methods" => [row("_ZN2da5NoHdr1fEii")]),
        "pair<int, int>" => Dict{String,Any}("methods" => [row("_ZNSt4pairIiiE4swapERS0_")]))
    symbols = [Dict{String,Any}("mangled" => m) for m in ("_ZN2da5HingeC2ERKNS_3VecES3_", "_ZNK2da5Hinge5countEii")]
    plan = _DA._default_argument_plan(sd, ra, symbols, ["*hidden*"])
    rows = plan["candidates"]

    # The calls on an object; each member that is not `const` also has the
    # same call on no object, a static member's (`static`), right after it.
    onobj = [r for r in rows if get(r, "static", false) != true]

    @testset "one candidate per shorter call, longest first" begin
        got = [(r["symbol"], r["name"], r["parameters"], r["omitted"]) for r in onobj]
        @test got == [
            ("_ZN2da5HingeC4ERKNS_3VecES3_", "Hinge", ["da::Vec const&"], 1),
            ("_ZN2da5HingeC4ERKNS_3VecES3_", "Hinge", String[], 2),
            ("_ZN2da5Hinge8setLimitEfffff", "setLimit", fill("float", 4), 1),
            ("_ZN2da5Hinge8setLimitEfffff", "setLimit", fill("float", 3), 2),
            ("_ZN2da5Hinge8setLimitEfffff", "setLimit", fill("float", 2), 3),
            ("_ZN2da5Hinge8setLimitEfffff", "setLimit", fill("float", 1), 4),
            ("_ZN2da5Hinge8setLimitEfffff", "setLimit", String[], 5),
            # count(int) is a member of its own: only the empty call is a
            # candidate of count(int, int). count(int) has that call too, as
            # its own row: which member a call is, the unit's IR says.
            ("_ZNK2da5Hinge5countEii", "count", String[], 2),
            ("_ZNK2da5Hinge5countEi", "count", String[], 1),
        ]
        @test [r["id"] for r in rows] == collect(0:length(rows)-1)
        # The static twins: every setLimit row (not const, no constructor), right after its own.
        twins = [(r["symbol"], r["parameters"], r["omitted"]) for r in rows if get(r, "static", false) == true]
        @test twins == [("_ZN2da5Hinge8setLimitEfffff", fill("float", n), 5 - n) for n in 4:-1:0]
        for (k, r) in enumerate(rows)
            get(r, "static", false) == true || continue
            prev = rows[k - 1]
            @test (prev["symbol"], prev["parameters"], get(prev, "static", false)) == (r["symbol"], r["parameters"], false)
        end
        by(sym, n) = only(r for r in onobj if r["symbol"] == sym && length(r["parameters"]) == n)
        c = by("_ZN2da5HingeC4ERKNS_3VecES3_", 1)
        @test (c["ctor"], c["const"], c["type"], c["class"], c["headers"]) == (true, false, "da::Hinge", "Hinge", hdr)
        @test c["defined"] == true                      # the symbol table has its C2
        @test c["demangled"] == "da::Hinge::Hinge(da::Vec const&)"
        s = by("_ZN2da5Hinge8setLimitEfffff", 2)
        @test (s["ctor"], s["defined"]) == (false, false)      # inline: the unit must define it
        @test s["demangled"] == "da::Hinge::setLimit(float, float)"
        @test by("_ZNK2da5Hinge5countEii", 0)["demangled"] == "da::Hinge::count() const"
        # Nothing for: a protected, implicit or deleted member, a destructor,
        # an operator, a member with no parameters, an excluded symbol, a
        # class template's specialization, a conflicted or headerless record,
        # a toolchain record.
        named = Set(r["symbol"] for r in rows)
        @test named == Set(["_ZN2da5HingeC4ERKNS_3VecES3_", "_ZN2da5Hinge8setLimitEfffff", "_ZNK2da5Hinge5countEii",
                            "_ZNK2da5Hinge5countEi"])
        # Metadata without `methods` rows (an older build), and no demangler: nothing.
        @test isempty(_DA._default_argument_plan(sd, Dict{String,Any}("Hinge" => Dict{String,Any}()), symbols, String[])["candidates"])
        @test isempty(_DA._default_argument_plan(sd, ra, symbols, String[]; demangle = _ -> nothing)["candidates"])
    end

    @testset "a row's line: the short call, on one line" begin
        by(sym, n) = only(r for r in onobj if r["symbol"] == sym && length(r["parameters"]) == n)
        m = _DA._default_argument_line(by("_ZN2da5Hinge8setLimitEfffff", 2))
        id = by("_ZN2da5Hinge8setLimitEfffff", 2)["id"]
        # The row names the member through `nonstatic` with its FULL parameter
        # list: a static member has no member pointer, so its row does not compile.
        @test m == "namespace replibuild_default { auto d$(id)(da::Hinge* self, replibuild_force::id<float> a0, " *
                   "replibuild_force::id<float> a1) -> decltype((void)replibuild_force::nonstatic<float, float, float, float, float>::m(" *
                   "&da::Hinge::setLimit), self->setLimit(static_cast<replibuild_force::id<float>&&>(a0), " *
                   "static_cast<replibuild_force::id<float>&&>(a1))) { return self->setLimit(" *
                   "static_cast<replibuild_force::id<float>&&>(a0), static_cast<replibuild_force::id<float>&&>(a1)); } }" *
                   "   // _ZN2da5Hinge8setLimitEfffff less 3"
        c = _DA._default_argument_line(by("_ZN2da5HingeC4ERKNS_3VecES3_", 1))
        @test occursin("void d$(by("_ZN2da5HingeC4ERKNS_3VecES3_", 1)["id"])(da::Hinge* self, replibuild_force::id<da::Vec const&> a0) " *
                       "{ ::new (static_cast<void*>(self)) da::Hinge(static_cast<replibuild_force::id<da::Vec const&>&&>(a0)); }", c)
        # A const member is called on a const object, so the const overload is the one taken.
        k = _DA._default_argument_line(by("_ZNK2da5Hinge5countEii", 0))
        @test occursin("(const da::Hinge* self) -> decltype((void)replibuild_force::nonstatic<int, int>::mc(&da::Hinge::count), self->count())", k)
        # A constructor has no static form and names nothing.
        @test !occursin("nonstatic", c)
        @test !any(l -> occursin('\n', l), (m, c, k))
        # A static member's row: no object, the member named through
        # `plainfn`, which has no overload for a member pointer, so for a
        # member that takes an object this row does not compile.
        st = only(r for r in rows if get(r, "static", false) == true && length(r["parameters"]) == 2)
        sl = _DA._default_argument_line(st)
        @test sl == "namespace replibuild_default { auto s$(st["id"])(replibuild_force::id<float> a0, " *
                    "replibuild_force::id<float> a1) -> decltype((void)replibuild_force::plainfn<float, float, float, float, float>::f(" *
                    "&da::Hinge::setLimit), da::Hinge::setLimit(static_cast<replibuild_force::id<float>&&>(a0), " *
                    "static_cast<replibuild_force::id<float>&&>(a1))) { return da::Hinge::setLimit(" *
                    "static_cast<replibuild_force::id<float>&&>(a0), static_cast<replibuild_force::id<float>&&>(a1)); } }" *
                    "   // _ZN2da5Hinge8setLimitEfffff less 3"
        s0 = only(r for r in rows if get(r, "static", false) == true && isempty(r["parameters"]))
        @test occursin("auto s$(s0["id"])() -> decltype((void)replibuild_force::plainfn<float, float, float, float, float>::f(", 
                       _DA._default_argument_line(s0))
        @test _DA._default_shim_prefix(7; static = true) == "_ZN18replibuild_default2s7E"
        # The symbol prefix a row's function has, whatever its parameters.
        @test _DA._default_shim_prefix(7) == "_ZN18replibuild_default2d7E"
        @test _DA._default_shim_prefix(123) == "_ZN18replibuild_default4d123E"
        @test !startswith("_ZN18replibuild_default3d12EPN2da5HingeE", _DA._default_shim_prefix(1))
    end

    @testset "the unit: rows after the constructors and members, each traced by its line" begin
        text = _DA._inline_ctor_unit_text(hdr, Any[], Any[], rows)
        @test occursin("namespace replibuild_force { template <class T> using id = T; }\n", text)
        @test occursin("template <class R, class C> static int m(R (C::*)(A...));", text)
        @test !occursin("static int m(R (*)(A...))", text)          # no overload a static member matches
        @test occursin("template <class R> static int f(R (*)(A...));", text)   # ...and none a member pointer does
        @test occursin("#include <new>", text)                       # placement new in a constructor row
        @test count("\nnamespace replibuild_default { ", text) == length(rows)
        traced = _DA._unit_row_of_line(text)
        @test sort([v[2] for v in values(traced) if v[1] === :default]) == collect(1:length(rows))
        @test all(v -> v[1] === :default, values(traced))
        lines = split(text, '\n')
        for (ln, (_, k)) in traced
            @test endswith(lines[ln], "// $(rows[k]["symbol"]) less $(rows[k]["omitted"])")
        end
        # No default rows: the unit is what it was.
        @test _DA._inline_ctor_unit_text(hdr, Any[], Any[]) == _DA._inline_ctor_unit_text(hdr, Any[], Any[], Any[])
        @test !occursin("replibuild_default", _DA._inline_ctor_unit_text(hdr, Any[], Any[]))
    end

    @testset "a surviving function takes the identity of the member it calls" begin
        p(name, c) = Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => "Cfloat")
        target = Dict{String,Any}("mangled" => "_ZN2da5Hinge8setLimitEfffff", "name" => "setLimit", "class" => "da::Hinge",
                                  "has_object_pointer" => true, "parameters_source" => "dwarf",
                                  "parameters" => Any[p("this", "Hinge*"), p("lo", "float"), p("hi", "float"),
                                                      p("soft", "float"), p("bias", "float"), p("relax", "float")])
        shim(sym, n) = Dict{String,Any}("mangled" => sym, "name" => "setLimit", "class" => "da::Hinge",
                                        "has_object_pointer" => false, "parameters_source" => "dwarf",
                                        "parameters" => Any[p("self", "Hinge*"); [p("a$(i-1)", "float") for i in 1:n]])
        static_target = Dict{String,Any}("mangled" => "_ZN2da5Hinge4makeEii", "name" => "make", "class" => "da::Hinge",
                                         "has_object_pointer" => false, "parameters_source" => "dwarf",
                                         "parameters" => Any[p("a", "int"), p("b", "int")])
        s2 = shim("_ZN18replibuild_default2d4EPN2da5HingeEff", 2)
        s_static = shim("_ZN18replibuild_default2d9EPN2da5HingeEi", 1)
        s_inferred = merge(shim("_ZN18replibuild_default3d11EPN2da5HingeEf", 1), Dict{String,Any}("parameters_source" => "inferred"))
        s_short = shim("_ZN18replibuild_default3d12EPN2da5HingeEf", 0)          # the object is missing
        s_orphan = shim("_ZN18replibuild_default3d13EPN2da5HingeEf", 1)         # its member has no entry
        other = Dict{String,Any}("mangled" => "_ZN2da5Hinge2loEv", "parameters" => Any[])
        # A static member's short call (`s<id>`): the prefix alone, no object.
        sshim(sym, n) = Dict{String,Any}("mangled" => sym, "name" => "make", "class" => "da::Hinge",
                                         "has_object_pointer" => false, "parameters_source" => "dwarf",
                                         "parameters" => Any[p("a$(i-1)", "int") for i in 1:n])
        st_ok = sshim("_ZN18replibuild_default3s20Ei", 1)
        st_member = sshim("_ZN18replibuild_default3s21Ef", 1)    # names a member that takes an object
        st_count = sshim("_ZN18replibuild_default3s22Eii", 2)    # its list is not the prefix
        # Every argument left out: no parameters, which a reading marks
        # `inferred` however it was read; its return type was read from DWARF.
        st_none = merge(sshim("_ZN18replibuild_default3s23Ev", 0),
                        Dict{String,Any}("parameters_source" => "inferred", "return_type_source" => "dwarf"))
        st_guess = merge(sshim("_ZN18replibuild_default3s24Ev", 0),
                         Dict{String,Any}("parameters_source" => "inferred", "return_type_source" => "inferred"))
        fns = Any[target, static_target, s2, s_static, s_inferred, s_short, s_orphan, other, st_ok, st_member, st_count,
                  st_none, st_guess]
        brow(sym, n, omitted; ctor = false) = Dict{String,Any}("symbol" => sym, "parameters" => fill("float", n),
                                                               "omitted" => omitted, "ctor" => ctor)
        bound = Dict{String,Any}(
            s2["mangled"] => brow("_ZN2da5Hinge8setLimitEfffff", 2, 3),
            s_static["mangled"] => brow("_ZN2da5Hinge4makeEii", 1, 1),
            s_inferred["mangled"] => brow("_ZN2da5Hinge8setLimitEfffff", 1, 4),
            s_short["mangled"] => brow("_ZN2da5Hinge8setLimitEfffff", 1, 4),
            s_orphan["mangled"] => brow("_ZN2da5Hinge7missingEff", 1, 1),
            st_ok["mangled"] => merge(brow("_ZN2da5Hinge4makeEii", 1, 1), Dict{String,Any}("static" => true)),
            st_member["mangled"] => merge(brow("_ZN2da5Hinge8setLimitEfffff", 1, 4), Dict{String,Any}("static" => true)),
            st_count["mangled"] => merge(brow("_ZN2da5Hinge4makeEii", 1, 1), Dict{String,Any}("static" => true)),
            st_none["mangled"] => merge(brow("_ZN2da5Hinge4makeEii", 0, 2), Dict{String,Any}("static" => true)),
            st_guess["mangled"] => merge(brow("_ZN2da5Hinge4makeEii", 0, 2), Dict{String,Any}("static" => true)))
        _DA._apply_default_argument_identity!(fns, bound)
        kept = [f["mangled"] for f in fns]
        # Removed: a static member's call on an object, one whose parameters
        # DWARF did not supply, one whose list is not the object plus the
        # prefix; a static call of a member that takes an object, and one
        # whose list is not the prefix.
        @test kept == [target["mangled"], static_target["mangled"], s2["mangled"], s_orphan["mangled"], other["mangled"],
                       st_ok["mangled"], st_none["mangled"]]
        @test st_none["has_object_pointer"] == false && isempty(st_none["parameters"])
        # A static member's short call: no object, the member's own names.
        @test st_ok["has_object_pointer"] == false
        @test [q["name"] for q in st_ok["parameters"]] == ["a"]
        @test st_ok["default_arguments"] == Dict{String,Any}("of" => "_ZN2da5Hinge4makeEii", "omitted" => 1, "static" => true)
        @test [q["name"] for q in s2["parameters"]] == ["this", "lo", "hi"]         # the member's own names
        @test s2["has_object_pointer"] == true
        @test s2["default_arguments"] == Dict{String,Any}("of" => "_ZN2da5Hinge8setLimitEfffff", "omitted" => 3)
        # A member with no entry of its own: the function still stands, with its own names.
        @test [q["name"] for q in s_orphan["parameters"]] == ["this", "a0"]
        # The member itself is untouched, and nothing happens with nothing bound.
        @test [q["name"] for q in target["parameters"]] == ["this", "lo", "hi", "soft", "bias", "relax"]
        @test !haskey(target, "default_arguments")
        before = deepcopy(fns)
        @test _DA._apply_default_argument_identity!(fns, Dict{String,Any}()) == before
    end

    @testset "a constructor's names skip the VTT of a class with a virtual base" begin
        # `Leaf(int width, int height = 3)` under `Mid : virtual Base`: the
        # base-object variant the identity finds first is `C2(this, vtt, width,
        # height)`, the VTT marked `artificial` by the parser. Read position by
        # position the short call was `(this, vtt)` (Hub poco, every stream
        # constructor with a default argument).
        p(name, c; artificial = false) = (d = Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => "Cint");
                                          artificial && (d["artificial"] = true); d)
        c2 = Dict{String,Any}("mangled" => "_ZN2vb4LeafC2Eii", "name" => "Leaf", "class" => "vb::Leaf",
                              "parameters_source" => "dwarf",
                              "parameters" => Any[p("this", "Leaf*"), p("vtt", "void**"; artificial = true),
                                                  p("width", "int"), p("height", "int")])
        c1 = Dict{String,Any}("mangled" => "_ZN2vb4LeafC1Eii", "name" => "Leaf", "class" => "vb::Leaf",
                              "parameters_source" => "dwarf",
                              "parameters" => Any[p("this", "Leaf*"), p("width", "int"), p("height", "int")])
        shim = Dict{String,Any}("mangled" => "_ZN18replibuild_default2d0EPN2vb4LeafEi", "name" => "Leaf",
                                "class" => "vb::Leaf", "parameters_source" => "dwarf",
                                "parameters" => Any[p("self", "Leaf*"), p("a0", "int")])
        heap = Dict{String,Any}("mangled" => "_ZN14replibuild_new2n0Ei", "name" => "n0", "class" => "",
                                "parameters_source" => "dwarf", "parameters" => Any[p("a0", "int")])
        crow(n, omitted) = Dict{String,Any}("symbol" => "_ZN2vb4LeafC4Eii", "parameters" => fill("int", n),
                                            "omitted" => omitted, "ctor" => true, "class" => "vb::Leaf")
        fns = Any[c2, c1, shim, heap]
        _DA._apply_default_argument_identity!(fns, Dict{String,Any}(shim["mangled"] => crow(1, 1)))
        _DA._apply_heap_identity!(fns, Dict{String,Any}(heap["mangled"] => crow(1, 1)))
        # One rule for both identities: the declaration's names, after `this`.
        @test [q["name"] for q in shim["parameters"]] == ["this", "width"]
        @test [q["name"] for q in heap["parameters"]] == ["width"]
        # A list that is the declaration's (no VTT) keeps its first name, and
        # an `artificial` first parameter that is not one more than the call's
        # list (an implicit copy constructor's source) is a name like any.
        @test [q["name"] for q in _DA._declared_parameters(c1, 2)] == ["width", "height"]
        @test [q["name"] for q in _DA._declared_parameters(c2, 2)] == ["width", "height"]
        copy_src = Dict{String,Any}("parameters" => Any[p("this", "T*"), p("other", "T const&"; artificial = true)])
        @test [q["name"] for q in _DA._declared_parameters(copy_src, 1)] == ["other"]
    end
end
