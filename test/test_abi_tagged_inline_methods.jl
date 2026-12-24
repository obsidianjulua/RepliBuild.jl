# =============================================================================
# Inline member functions whose symbols carry an ABI tag (2026-12-12)
#
# Under libstdc++ `std::string` is `std::__cxx11::basic_string`, tagged
# `cxx11`, and a function whose return type carries a tag its parameters do
# not gets the tag in its own name: `const std::string& text() const` is
# `text[abi:cxx11]() const`, `_ZNK2tg5Label4textB5cxx11Ev`. The forced unit
# refused every such member as "cannot be named in C++", so no inline getter
# returning a string was ever defined (yaml-cpp's `Node::Scalar()`, 73 members
# of POCO). The tag is part of the symbol and of its demangling, never of what
# a source file writes: the unit now spells the member without it
# (`_without_abi_tags`) and clang puts it back into the symbol it emits, and
# every name the unit makes and the build reads back from its IR is read with
# the tags after it (`_source_name_at`, `_forced_row_function`,
# `_forced_row_constant`), as `[types] instantiate` and the virtual-call rows
# already read them.
#
# Toolchain-free. test_abi_tagged_inline_methods_live.jl builds
# test/abi_tag_inline_test and calls the members through the wrapper.
# =============================================================================

using Test
using RepliBuild

const _AT = RepliBuild.Compiler

@testset "ABI-tagged inline member functions" begin

    @testset "the spelling leaves the tags out, and is the untagged member's" begin
        sp = _AT._method_spelling
        cases = [
            # A getter by `const&` and one by value: `const`, tagged by the return.
            ("tg::Label::text[abi:cxx11]() const", "tg::Label::text() const"),
            ("tg::Label::upper[abi:cxx11]()", "tg::Label::upper()"),
            # A static member (no `const`): one spelling, as for any static.
            ("nf::NF::format[abi:cxx11](double, int)", "nf::NF::format(double, int)"),
            # An operator: `operator()`'s own parens are its name, the tag after them.
            ("geo::V::operator()[abi:cxx11](int) const", "geo::V::operator()(int) const"),
            ("geo::V::operator+=[abi:cxx11](geo::V const&)", "geo::V::operator+=(geo::V const&)"),
            # Two tags, an explicit one and one from the return type.
            ("tg::Label::both[abi:cxx11][abi:v2](int) const", "tg::Label::both(int) const"),
            # A tagged class, and a tagged parameter type.
            ("at::Tagged[abi:t1]::get() const", "at::Tagged::get() const"),
            ("at::Box::put(at::Tagged[abi:t1] const&, int)", "at::Box::put(at::Tagged const&, int)"),
            ("ns::Outer[abi:o]::Inner::f[abi:cxx11]()", "ns::Outer::Inner::f()"),
        ]
        for (tagged, plain) in cases
            s = sp(tagged)
            @test (tagged, s) == (tagged, sp(plain))
            @test s !== nothing && !occursin("[abi:", s.type * s.name * join(s.parameters))
        end
        s = sp("tg::Label::text[abi:cxx11]() const")
        @test s == (type = "tg::Label", name = "text", parameters = String[], isconst = true, ref = "", structor = false)
        @test sp("geo::V::operator()[abi:cxx11](int) const").name == "operator()"
        @test sp("at::Box::put(at::Tagged[abi:t1] const&, int)").parameters == ["at::Tagged const&", "int"]
        # A constructor or destructor never inherits a tag (it has no return
        # type); an explicit one, or its class's, is still a structor, which the
        # member plan passes over.
        @test sp("at::Tagged[abi:t1]::Tagged(int)").structor
        @test sp("at::Tagged[abi:t1]::~Tagged()").structor
        @test sp("at::L::L[abi:x](int)").structor
        # What the unit cannot name is refused as before, tag or not.
        for bad in ("std::string[abi:cxx11] tg::Label::as<int>() const",   # a member template
                    "tg::Label::f[abi:cxx11]() volatile", "tg::Label::f[abi:cxx11](char const*, ...)",
                    "(anonymous namespace)::C::f[abi:cxx11](int)", "f[abi:cxx11](int)")
            @test (bad, sp(bad)) == (bad, nothing)
        end
        # A tag and a ref-qualifier together: the short call keeps both.
        rq = sp("tg::Label::f[abi:cxx11](int, int) &&")
        @test (rq.name, rq.ref, rq.parameters) == ("f", "&&", ["int", "int"])
        @test _AT._short_call_demangled("tg::Label::f[abi:cxx11](int, int) &&", rq, 1) == "tg::Label::f[abi:cxx11](int)&&"
        # The demangled-name helper is one, and leaves a name with no tag alone.
        @test _AT._without_abi_tags("vr::Shape::name[abi:cxx11]() const") == "vr::Shape::name() const"
        @test _AT._without_abi_tags("im::Body::position() const") == "im::Body::position() const"
    end

    # Hand-made metadata, demangled by table: what this host's demangler says
    # is not under test here.
    hdr = ["/src/tg/include/tg.h"]
    def(; kw...) = merge(Dict{String,Any}("kind" => "class", "decl_files" => hdr),
                         Dict{String,Any}(String(k) => v for (k, v) in kw))
    dm = Dict(
        "_ZNK2tg5Label4textB5cxx11Ev" => "tg::Label::text[abi:cxx11]() const",
        "_ZNK2tg5Label5upperB5cxx11Ev" => "tg::Label::upper[abi:cxx11]() const",
        "_ZNK2tg5Label3padB5cxx11Eic" => "tg::Label::pad[abi:cxx11](int, char) const",
        "_ZN2tg5Label6repeatB5cxx11Eci" => "tg::Label::repeat[abi:cxx11](char, int)",
        "_ZNK2tg5LabelclB5cxx11Ei" => "tg::Label::operator()[abi:cxx11](int) const",
        "_ZNK2tg5Label4bothB2v2B5cxx11Ei" => "tg::Label::both[abi:cxx11][abi:v2](int) const",
        "_ZNK2tg5Label6lengthEv" => "tg::Label::length() const",
        "_ZNK2tg5Label7definedB5cxx11Ev" => "tg::Label::defined[abi:cxx11]() const",
        "_ZN2tg5LabelC4ERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE" =>
            "tg::Label::Label(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > const&)",
        "_ZNK2tg6TaggedB2t13getEv" => "tg::Tagged[abi:t1]::get() const",
        "_ZN2tg6TaggedB2t1C4Ei" => "tg::Tagged[abi:t1]::Tagged(int)")
    demangle(s) = get(dm, s, nothing)
    row(sym) = Dict{String,Any}("symbol" => sym, "accessibility" => "public", "artificial" => false,
                                "deleted" => false, "virtual" => false)
    label = ["_ZNK2tg5Label4textB5cxx11Ev", "_ZNK2tg5Label5upperB5cxx11Ev", "_ZNK2tg5Label3padB5cxx11Eic",
             "_ZN2tg5Label6repeatB5cxx11Eci", "_ZNK2tg5LabelclB5cxx11Ei", "_ZNK2tg5Label4bothB2v2B5cxx11Ei",
             "_ZNK2tg5Label6lengthEv", "_ZNK2tg5Label7definedB5cxx11Ev"]
    sd = Dict{String,Any}("Label" => def(), "Tagged" => def(kind = "struct"))
    ra = Dict{String,Any}(
        "Label" => Dict{String,Any}("methods" => [row(s) for s in label],
                                    "constructors" => [row("_ZN2tg5LabelC4ERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE")]),
        "Tagged" => Dict{String,Any}("methods" => [row("_ZNK2tg6TaggedB2t13getEv")],
                                     "constructors" => [row("_ZN2tg6TaggedB2t1C4Ei")]))
    # `defined()` is the library's own: never forced.
    symbols = [Dict{String,Any}("mangled" => "_ZNK2tg5Label7definedB5cxx11Ev",
                                "demangled" => "tg::Label::defined[abi:cxx11]() const")]

    @testset "the member plan forces a tagged member by its symbol, spelled without the tag" begin
        plan = _AT._inline_method_plan(sd, ra, symbols, String[]; demangle = demangle)
        @test isempty(plan["skipped"])
        by = Dict(String(f["symbol"]) => f for f in plan["forced"])
        @test sort(collect(keys(by))) == sort([s for s in vcat(label, ["_ZNK2tg6TaggedB2t13getEv"])
                                               if s != "_ZNK2tg5Label7definedB5cxx11Ev"])
        t = by["_ZNK2tg5Label4textB5cxx11Ev"]
        @test (t["type"], t["name"], t["parameters"], t["const"]) == ("tg::Label", "text", String[], true)
        r = by["_ZN2tg5Label6repeatB5cxx11Eci"]
        @test (r["name"], r["parameters"], r["const"]) == ("repeat", ["char", "int"], false)
        @test by["_ZNK2tg5LabelclB5cxx11Ei"]["name"] == "operator()"
        @test by["_ZNK2tg5Label4bothB2v2B5cxx11Ei"]["name"] == "both"
        @test by["_ZNK2tg6TaggedB2t13getEv"]["type"] == "tg::Tagged"
        # The row's line names the member as source does; the symbol, tags
        # and all, is its comment and its key.
        lines = Dict(String(f["symbol"]) => _AT._inline_method_line(k - 1, f) for (k, f) in enumerate(plan["forced"]))
        @test endswith(lines["_ZNK2tg5Label4textB5cxx11Ev"],
                       "replibuild_force::args<>::mc(&tg::Label::text);   // _ZNK2tg5Label4textB5cxx11Ev")
        @test occursin("replibuild_force::args<char, int>::m(&tg::Label::repeat);", lines["_ZN2tg5Label6repeatB5cxx11Eci"])
        @test occursin("replibuild_force::args<int>::mc(&tg::Label::operator());", lines["_ZNK2tg5LabelclB5cxx11Ei"])
        @test occursin("replibuild_force::args<>::mc(&tg::Tagged::get);", lines["_ZNK2tg6TaggedB2t13getEv"])
        @test !any(l -> occursin("[abi:", split(l, "//")[1]), values(lines))
        # Named through a call (a function template beside it), still no tag.
        bc = merge(by["_ZNK2tg5Label4textB5cxx11Ev"], Dict{String,Any}("by_call" => true))
        @test !occursin("[abi:", split(_AT._inline_method_line(0, bc), "//")[1])
    end

    @testset "a tagged class's constructor is spelled without the tag" begin
        plan = _AT._inline_constructor_plan(sd, ra, symbols, String[]; demangle = demangle)
        by = Dict(String(f["symbol"]) => f for f in plan["forced"])
        @test by["_ZN2tg6TaggedB2t1C4Ei"]["type"] == "tg::Tagged"
        @test by["_ZN2tg6TaggedB2t1C4Ei"]["parameters"] == ["int"]
        @test isempty(plan["skipped"])
        # The helper the thunk generator reads is unchanged: it refuses a tag.
        @test _AT._constructor_spelling("tg::Tagged[abi:t1]::Tagged(int)") === nothing
        heap = _AT._heap_constructor_plan(sd, ra, symbols, String[]; demangle = demangle)
        @test any(h -> h["symbol"] == "_ZN2tg6TaggedB2t1C4Ei" && h["type"] == "tg::Tagged", heap["candidates"])
    end

    @testset "a tagged member's short calls keep its tagged name" begin
        rows = _AT._default_argument_plan(sd, ra, symbols, String[]; demangle = demangle)["candidates"]
        pad = [r for r in rows if r["symbol"] == "_ZNK2tg5Label3padB5cxx11Eic"]
        @test [(r["parameters"], get(r, "static", false), r["demangled"]) for r in pad] ==
              [(["int"], false, "tg::Label::pad[abi:cxx11](int) const"),
               (String[], false, "tg::Label::pad[abi:cxx11]() const")]
        rep = [r for r in rows if r["symbol"] == "_ZN2tg5Label6repeatB5cxx11Eci"]
        # A member that is not `const` has the call on no object as well.
        @test [(r["parameters"], get(r, "static", false), r["demangled"]) for r in rep] ==
              [(["char"], false, "tg::Label::repeat[abi:cxx11](char)"),
               (["char"], true, "tg::Label::repeat[abi:cxx11](char)"),
               (String[], false, "tg::Label::repeat[abi:cxx11]()"),
               (String[], true, "tg::Label::repeat[abi:cxx11]()")]
        # The member's name up to its parameter list, tags included, which is
        # what the wrapper names a member by (`at_Label_pad_abi_cxx11` for both
        # the member and its short call: the live test).
        for r in vcat(pad, rep)
            @test first(split(r["demangled"], '(')) == first(split(dm[r["symbol"]], '('))
        end
        # The lines spell the member without its tag.
        for r in vcat(pad, rep)
            l = _AT._default_argument_line(r; probe = true)
            @test !occursin("[abi:", split(l, "//")[1])
        end
        @test occursin("self->pad(", _AT._default_argument_line(pad[1]))
        @test occursin("tg::Label::repeat(", _AT._default_argument_line(rep[2]))
        # A member with no tag: the name built from the spelling, as it was.
        sp = _AT._method_spelling("im::Body::scale(float, float) const")
        @test _AT._short_call_demangled("im::Body::scale(float, float) const", sp, 1) == "im::Body::scale(float) const"
        @test _AT._short_call_demangled("im::Body::scale(float, float) const", sp, 0) == "im::Body::scale() const"
        sp2 = _AT._method_spelling("im::Body::f(std::pair<int, int>, int)")
        @test _AT._short_call_demangled("im::Body::f(std::pair<int, int>, int)", sp2, 1) ==
              "im::Body::f(std::pair<int, int>)"
        # Tagged parameter types keep their tags in the identity.
        sp3 = _AT._method_spelling("at::Box::put(at::Tagged[abi:t1] const&, int)")
        @test _AT._short_call_demangled("at::Box::put(at::Tagged[abi:t1] const&, int)", sp3, 1) ==
              "at::Box::put(at::Tagged[abi:t1] const&)"
    end

    @testset "the unit's functions and constants are read with their tags" begin
        R = _AT._forced_row_function
        @test R("_ZN18replibuild_default2d3EPN2tg5LabelE") == ("replibuild_default", 'd', 3)
        @test R("_ZN18replibuild_default2d3B5cxx11EPKN2tg5LabelEi") == ("replibuild_default", 'd', 3)
        @test R("_ZN18replibuild_default2s1B5cxx11Ec") == ("replibuild_default", 's', 1)
        @test R("_ZN18replibuild_default3s12B2v2B5cxx11Ec") == ("replibuild_default", 's', 12)
        @test R("_ZN18replibuild_virtual2v0B5cxx11EPKN2vr5ShapeE") == ("replibuild_virtual", 'v', 0)
        @test R("_ZN14replibuild_new2n2B2t1Ei") == ("replibuild_new", 'n', 2)
        @test R("_ZN16replibuild_checkL2c3EPKN2tg5LabelE") == ("replibuild_check", 'c', 3)
        @test R("_ZN16replibuild_check2c3EPKN2tg5LabelE") == ("replibuild_check", 'c', 3)
        # Not a row function: a source name that is no tag (`Bx` reads as one
        # only with its length), a library's own name, a nested one.
        for n in ("_ZN18replibuild_default2d3BxEv", "_ZN2tg5Label4textB5cxx11Ev", "_ZNK2tg5Label3padB5cxx11Eic",
                  "_ZN16replibuild_force3delIN2at6TaggedB2t1EEEvPT_", "_ZN18replibuild_default2dxEv",
                  "_ZN18replibuild_default2d3", "replibuild_default", "")
            @test (n, R(n)) == (n, nothing)
        end
        C = _AT._forced_row_constant
        @test C("_ZL21replibuild_instance_0", "replibuild_instance_") == 0
        @test C("_ZL21replibuild_instance_0B5cxx11", "replibuild_instance_") == 0
        @test C("_ZL22replibuild_instance_12B2v2B5cxx11", "replibuild_instance_") == 12
        @test C("_ZL19replibuild_member_0B5cxx11", "replibuild_instance_") === nothing
        @test C("_ZL21replibuild_instance_0B5cxx11x", "replibuild_instance_") === nothing
        @test C("_ZL22replibuild_instance_0x", "replibuild_instance_") === nothing
        # `_row_bodies`: a static member's short call returning `std::string`
        # is tagged, and was not read: its row had no body and was dropped.
        bodies = _AT._row_bodies(Dict(
            "_ZN18replibuild_default2s1B5cxx11Ec" => ["_ZN2tg5Label6repeatB5cxx11Eci"],
            "_ZN18replibuild_default2d4B5cxx11EPKN2tg5LabelEi" => ["_ZNK2tg5Label3padB5cxx11Eic"],
            "_ZN16replibuild_checkL2c4EPKN2tg5LabelEi" => ["_ZNK2tg5Label3padB5cxx11Eic"],
            "_ZN14replibuild_new2n2B2t1Ei" => ["_ZN2tg6TaggedB2t1C1Ei"],
            "_ZN18replibuild_virtual2v9B5cxx11EPKN2vr5ShapeE" => ["x"],
            "_ZNK2tg5Label4textB5cxx11Ev" => ["y"]))
        @test sort(collect(keys(bodies))) == [('c', 4), ('d', 4), ('n', 2), ('s', 1)]
        @test _AT._row_selects_its_member(bodies, Dict{String,Any}("id" => 1, "symbol" => "_ZN2tg5Label6repeatB5cxx11Eci",
                                                                   "static" => true))
        @test _AT._row_selects_its_member(bodies, Dict{String,Any}("id" => 4, "symbol" => "_ZNK2tg5Label3padB5cxx11Eic"))
        @test _AT._row_selects_its_member(bodies, Dict{String,Any}("id" => 2, "symbol" => "_ZN2tg6TaggedB2t1C4Ei");
                                          heap = true)
        # `[types] instantiate`'s constants, read off IR, tagged or not.
        mktempdir() do dir
            ll = joinpath(dir, "unit.ll")
            write(ll, """
            @_ZL21replibuild_instance_0 = internal constant ptr @_Z3addii, align 8
            @_ZL21replibuild_instance_1B5cxx11 = internal constant ptr @_ZN2tg4nameB5cxx11Ev, align 8
            @_ZL21replibuild_instance_2B2v2B5cxx11 = internal constant { i64, i64 } { i64 ptrtoint (ptr @_ZNK2tg5Label4textB5cxx11Ev to i64), i64 0 }, align 8
            @_ZL19replibuild_member_0B5cxx11 = internal constant ptr @_ZNK2tg5Label5upperB5cxx11Ev, align 8
            define i32 @_Z3addii(i32 %a, i32 %b) {
              ret i32 0
            }
            """)
            @test _AT._instance_symbols(ll) == Dict(0 => ["_Z3addii"], 1 => ["_ZN2tg4nameB5cxx11Ev"],
                                                    2 => ["_ZNK2tg5Label4textB5cxx11Ev"])
        end
    end
end
