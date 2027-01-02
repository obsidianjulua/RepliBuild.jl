# =============================================================================
# Functions the recipe names: `[types] instantiate` (2026-12-02)
#
# A function template has no code until something names a specialization of
# it, and an inline function none until something calls it, so a library of
# headers (Boost.Math) or a function nothing of the library calls (Jolt's
# `JPH::RegisterTypes()`) was wrapped through a hand-written file of explicit
# instantiations. `[types] instantiate` names the functions; a generated unit
# takes each one's address (Compiler.generate_instantiated_functions).
#
# Toolchain-free: the key's way through the config (load, save, the default,
# forced re-discovery, the projects that refuse it), how an entry is read,
# the unit's text, which row a line is, what each row's constant names in
# IR, and the error text for a refused entry. test_instantiate_live.jl
# builds test/instantiate_test.
# =============================================================================

using Test
using RepliBuild
using TOML

const _IN = RepliBuild.Compiler
const _INC = RepliBuild.ConfigurationManager

@testset "[types] instantiate" begin

    @testset "the key loads, saves, defaults to empty and survives discover(force=true)" begin
        mktempdir() do dir
            toml = joinpath(dir, "replibuild.toml")
            write(toml, """
            [project]
            name = "inst"

            [wrap]
            language = "cpp"

            [types]
            instantiate = ["ns::f<double>", " ns::C::g(int) const "]
            """)
            cfg = _INC.load_config(toml)
            @test cfg.types.instantiate == ["ns::f<double>", "ns::C::g(int) const"]
            _INC.save_config(cfg)
            @test TOML.parsefile(toml)["types"]["instantiate"] == ["ns::f<double>", "ns::C::g(int) const"]
            @test _INC.load_config(toml).types.instantiate == ["ns::f<double>", "ns::C::g(int) const"]
            write(toml, "[project]\nname = \"inst\"\n")
            cfg0 = _INC.load_config(toml)
            @test cfg0.types.instantiate == String[]
            _INC.save_config(cfg0)
            @test !haskey(get(TOML.parsefile(toml), "types", Dict()), "instantiate")
        end
        @test ("types", "instantiate") in RepliBuild.Discovery.PRESERVED_TOML_KEYS
    end

    @testset "a project that compiles no generated unit refuses the key at load" begin
        mktempdir() do dir
            toml = joinpath(dir, "replibuild.toml")
            write(toml, """
            [project]
            name = "inst"

            [wrap]
            language = "c"

            [types]
            instantiate = ["f"]
            """)
            err = try _INC.load_config(toml); nothing catch e; sprint(showerror, e) end
            @test err !== nothing && occursin("[types] instantiate names C++ functions", err) &&
                  occursin("\"c\"", err)
        end
        mk(lang) = _INC.WrapConfig(true, :clang, lang, "", true, Dict{String,Vector{Vector{String}}}(), "",
                                   Dict{String,Dict{String,Any}}(), String[], String[], String[], false,
                                   String[], String[], Dict{String,String}(),
                                   _INC.Tier1Config(false, String[], 64, false), Dict{String,String}(), String[], Dict{String,Union{String,Int}}(),
                                   Dict{String,String}())
        types(entries) = _INC.TypesConfig(:warn, true, false, true, Dict{String,String}(),
                                          String[], String[], String[], entries)
        # A Rust project lists its generic functions in [rust] instantiate.
        err = try _INC._check_instantiate(types(["f"]), mk(:rust), nothing, "r.toml"); nothing
              catch e; sprint(showerror, e) end
        @test err !== nothing && occursin("[rust] instantiate", err)
        # A graph recipe states its entries per library.
        err = try _INC._check_instantiate(types(["f"]), mk(:cpp), :a_graph, "g.toml"); nothing
              catch e; sprint(showerror, e) end
        @test err !== nothing && occursin("Write them under [graph.types.<target>]", err)
        # Nothing listed: every project takes it, the config unchanged.
        t0 = types(String[])
        @test _INC._check_instantiate(t0, mk(:c), :a_graph, "x.toml") === t0
        t1 = types(["f"])
        @test _INC._check_instantiate(t1, mk(:cpp), nothing, "x.toml") === t1
    end

    @testset "an entry: the name, the parameter list, const" begin
        p(e) = _IN._parse_instance_entry(e)
        @test p("boost::math::tgamma<double>") == (name = "boost::math::tgamma<double>", params = nothing, isconst = false, ref = "")
        @test p("boost::math::tgamma<double>(double)") == (name = "boost::math::tgamma<double>", params = "double", isconst = false, ref = "")
        @test p("ns::C::get() const") == (name = "ns::C::get", params = "", isconst = true, ref = "")
        @test p("f(void)") == (name = "f", params = "", isconst = false, ref = "")
        # noexcept picks nothing and is dropped.
        @test p("ns::bump(int) noexcept") == (name = "ns::bump", params = "int", isconst = false, ref = "")
        @test p("ns::C::g(int) const noexcept") == (name = "ns::C::g", params = "int", isconst = true, ref = "")
        # Parentheses inside template arguments are not a parameter list.
        @test p("ns::Quad<double, 15>::integrate<double (*)(double)>") ==
              (name = "ns::Quad<double, 15>::integrate<double (*)(double)>", params = nothing, isconst = false, ref = "")
        # ...and a parameter list holding a function pointer is read whole.
        @test p("ns::Quad<double, 15>::integrate<double (*)(double)>(double (*)(double), double, double)") ==
              (name = "ns::Quad<double, 15>::integrate<double (*)(double)>",
               params = "double (*)(double), double, double", isconst = false, ref = "")
        # An operator's own parentheses are its name.
        @test p("ns::C::operator()") == (name = "ns::C::operator()", params = nothing, isconst = false, ref = "")
        @test p("ns::C::operator()(int) const") == (name = "ns::C::operator()", params = "int", isconst = true, ref = "")
        # A ref-qualifier, after `const` where there is one.
        @test p("ns::C::f(int) &") == (name = "ns::C::f", params = "int", isconst = false, ref = "&")
        @test p("ns::C::f(int)&&") == (name = "ns::C::f", params = "int", isconst = false, ref = "&&")
        @test p("ns::C::f() const&") == (name = "ns::C::f", params = "", isconst = true, ref = "&")
        @test p("ns::C::f() const & noexcept") == (name = "ns::C::f", params = "", isconst = true, ref = "&")
        @test p("ns::C::operator int&") == (name = "ns::C::operator int&", params = nothing, isconst = false, ref = "")
        @test occursin("no parameter list", p("ns::C::operator() &"))
        # A constructor template's instance: whether the name is one is the compiler's to say.
        @test p("ns::C::C(const int&)") == (name = "ns::C::C", params = "const int&", isconst = false, ref = "")
        # What is wrong with an entry, said.
        @test p("   ") == "an empty entry"
        @test p("f) const") isa String
        @test occursin("balance", p("f(int))"))
        @test occursin("no parameter list", p("ns::f const"))
        @test occursin("no function name", p("(int)"))
    end

    @testset "the unit: the headers, the helper, one row per entry on its own line" begin
        entries = Any[(e, _IN._parse_instance_entry(e)) for e in
                      ["ns::f<double>", "ns::f<int>(int, int)", "ns::C::get() const"]]
        text = _IN._instantiate_unit_text(["lib.hpp", "<vector>", "\"q.h\""], entries)
        @test occursin("#include \"lib.hpp\"\n#include <vector>\n#include \"q.h\"\n", text)
        @test occursin("template <class... A> struct instance {", text)
        @test occursin("\nRB_INSTANCE replibuild_instance_0 = &ns::f<double>;   // ns::f<double>\n", text)
        @test occursin("\nRB_INSTANCE replibuild_instance_1 = replibuild_force::instance<int, int>::m(&ns::f<int>);   // ns::f<int>(int, int)\n", text)
        @test occursin("\nRB_INSTANCE replibuild_instance_2 = replibuild_force::instance<>::mc(&ns::C::get);   // ns::C::get() const\n", text)
        rows = _IN._instance_row_of_line(text)
        @test sort!(collect(values(rows))) == [0, 1, 2]
        lines = split(text, '\n')
        for (line, r) in rows
            @test startswith(lines[line], "RB_INSTANCE replibuild_instance_$(r) = ")
        end
        # Nothing listed: the include block alone, which is what is compiled first.
        @test isempty(_IN._instance_row_of_line(_IN._instantiate_unit_text(["lib.hpp"], Any[])))
        # No row named through a call: no helper for one, the unit as it was.
        @test !occursin("pick_exact", text) && !occursin("RB_PICK_RETURNS", text)
    end

    # Functions with no address to take (2026-12-23): a constructor template's
    # instance, and a friend defined inside its class.
    @testset "a function named by a use: a constructor template, a hidden friend" begin
        # How a refused row is named next: `why` is clang's, `kind` its scope's.
        pe = _IN._parse_instance_entry
        nf = _IN._next_form
        (none, deduce) = ("no member named 'swap' in namespace 'mini'", "no matching function for call to 'm'")
        @test nf(pe("mini::swap(int)"), nothing, none, :free) === :friend
        @test nf(pe("mini::swap(int)"), nothing, deduce, :free) === :free
        @test nf(pe("mini::swap(int)"), :free, "no matching function for call to 'pick_instance_0'", :free) === :friend
        @test nf(pe("mini::swap(int)"), :friend, none, :free) === nothing
        @test nf(pe("mini::swap"), nothing, none, :free) === nothing             # no list: nothing to call it with
        @test nf(pe("mini::C::f(int)"), nothing, none, :member) === nothing      # a member is no friend
        @test nf(pe("mini::C::f(int) const"), nothing, deduce, :member) === :member
        @test nf(pe("mini::Alias::Box(int)"), nothing, "qualified reference to 'Box' is a constructor name rather than a type", :member) === :ctor

        # Written with template arguments, which C++ has no way to write.
        ctor = "qualified reference to 'V' is a constructor name rather than a template name in this context"
        e = "ns::V<long>::V<const long&>(const long&)"
        @test nf(pe(e), nothing, ctor, :member) === nothing
        @test occursin("write the parameter list alone (`ns::V<long>::V(const long&)`)", _IN._instance_row_error(e, pe(e), ctor))

        entries = Any[(e, pe(e)) for e in ["ct::Box::Box(const int&)", "mini::operator==(const mini::B&, mini::B)", "mini::f(int)"]]
        picks = Dict(0 => :ctor, 1 => :friend)
        text = _IN._instantiate_unit_text(["h.hpp"], entries; picks = picks)
        @test occursin("\ntemplate ct::Box::Box(const int&);   // ct::Box::Box(const int&)\n", text)
        @test occursin("static void replibuild_use_1(id<const mini::B&> a0, id<mini::B> a1) { (void)operator==(" *
                       "static_cast<id<const mini::B&>&&>(a0), static_cast<id<mini::B>&&>(a1)); } }   // mini::operator==", text)
        @test !occursin("replibuild_use_0", text)                                # a constructor's use is the probe's
        @test !occursin("pick_exact", text)
        ptext = _IN._instantiate_unit_text(["h.hpp"], entries; picks = picks, probe = true)
        @test occursin("static void replibuild_use_0(void* p, id<const int&> a0) { ::new (p) ::ct::Box(" *
                       "static_cast<id<const int&>&&>(a0)); } } template ct::Box::Box(const int&);", ptext)
        @test sort!(collect(values(_IN._instance_row_of_line(ptext)))) == [0, 1, 2]
        # No such row: the unit has no helper for one.
        @test !occursin("id = T", _IN._instantiate_unit_text(["h.hpp"], entries[3:3]))
    end

    @testset "which function a use names, read off the unit's IR" begin
        ir = """
        @_ZN2ct3BoxC1IiEERKT_ = weak_odr dso_local unnamed_addr alias void (ptr, ptr), ptr @_ZN2ct3BoxC2IiEERKT_
        define weak_odr dso_local void @_ZN2ct3BoxC2IiEERKT_(ptr %0, ptr %1) {
          ret void
        }
        define internal void @_ZN16replibuild_forceL16replibuild_use_0EPvRKi(ptr %0, ptr %1) {
          call void @_ZN2ct3BoxC1IiEERKT_(ptr %0, ptr %1)
        }
        define internal void @_ZN16replibuild_forceL16replibuild_use_1EPvc(ptr %0, i8 %1) {
          call void @_ZN2ct3BoxC1Ec(ptr %0, i8 %1)
        }
        define internal void @_ZN16replibuild_forceL16replibuild_use_2EN4mini2v13DayERKS2_(i32 %0, ptr %1) {
          call void @_ZN4mini2v13DayC1EOS1_(ptr %0, ptr %1)
          %3 = call i1 @_ZN4mini2v1eqENS0_3DayERKS1_(i32 %0, ptr %1)
        }
        define internal void @_ZN16replibuild_forceL16replibuild_use_3EN4mini2v13DayEl(i32 %0, i64 %1) {
          %3 = call i32 @_ZN4mini2v14joinENS0_3DayEi(i32 %0, i32 1)
        }
        define internal void @_ZN16replibuild_forceL16replibuild_use_4EN4mini2v13DayE(i32 %0) {
          ret void
        }
        """
        (path, io) = mktemp(); write(io, ir); close(io)
        pe = _IN._parse_instance_entry
        u = _IN._use_row_symbols(path, Dict{Int,Any}(
            0 => (pe("ct::Box::Box(const int&)"), :ctor), 1 => (pe("ct::Box::Box(char)"), :ctor),
            2 => (pe("mini::operator==(mini::Day, const mini::Day&)"), :friend),     # the inline namespace unwritten
            3 => (pe("mini::join(mini::Day, long)"), :friend), 4 => (pe("mini::gone(mini::Day)"), :friend)))
        @test sort(u[0][1]) == ["_ZN2ct3BoxC1IiEERKT_", "_ZN2ct3BoxC2IiEERKT_"] && isempty(u[0][2])
        @test isempty(u[1][1]) && occursin("another constructor", u[1][2])
        @test u[2][1] == ["_ZN4mini2v1eqENS0_3DayERKS1_"] && isempty(u[2][2])
        @test isempty(u[3][1]) && occursin("reaches `mini::v1::join(mini::v1::Day, int)`", u[3][2])
        @test isempty(u[4][1]) && occursin("always_inline", u[4][2])
    end

    # A plain overload whose overload set also holds a function template: the
    # address of such a set deduces no return type, so the row is written
    # again with a helper that names the function through a call.
    @testset "a row named through a call: the helper first, the row's own way tried first, one line" begin
        @test _IN._split_qualified("ov::Box::set") == ("ov::Box", "set")
        @test _IN._split_qualified("twice") == (nothing, "twice")
        @test _IN._split_qualified("YAML::operator<<") == ("YAML", "operator<<")
        @test _IN._split_qualified("ns::C<a::b, 3>::operator()") == ("ns::C<a::b, 3>", "operator()")
        @test _IN._split_qualified("ns::Grid<float, 4>::sum_as<double>") == ("ns::Grid<float, 4>", "sum_as<double>")
        @test _IN._split_qualified("ns::f<std::map<int, int>>") == ("ns", "f<std::map<int, int>>")
        @test _IN._split_qualified("ns::operator_x") == ("ns", "operator_x")
        @test _IN._split_qualified("::g") == ("", "g")

        entries = Any[(e, _IN._parse_instance_entry(e)) for e in
                      ["ov::Box::set(double)", "ov::twice(double)", "ov::Box::get() const", "ov::f<int>", "ov::h(int)"]]
        text = _IN._instantiate_unit_text(["box.hpp"], entries; picks = Dict(0 => :member, 1 => :free, 2 => :member))
        @test occursin("template <class R, class C, class... A> struct pick_exact {", text)
        @test occursin("#define RB_PICK_RETURNS(...) -> decltype(__VA_ARGS__) { return __VA_ARGS__; }\n", text)
        # The row's own helper first, then the call: on an object of the
        # scope for a member (const for a const entry), on none for a free
        # function; every name qualified from the global namespace.
        @test occursin("\nnamespace replibuild_force { template <class... Z> constexpr auto pick_instance_0(int) " *
                       "RB_PICK_RETURNS(instance<Z...>::m(&::ov::Box::set)) template <class... Z> constexpr auto " *
                       "pick_instance_0(long) RB_PICK_RETURNS(pick_exact<decltype(pick_val< ::ov::Box&>().set(" *
                       "pick_val<Z>()...)), ::ov::Box, Z...>::m(&::ov::Box::set)) } RB_INSTANCE replibuild_instance_0 = " *
                       "replibuild_force::pick_instance_0<double>(0);   // ov::Box::set(double)\n", text)
        @test occursin("RB_PICK_RETURNS(pick_exact<decltype(::ov::twice(pick_val<Z>()...)), pick_none, Z...>::m(&::ov::twice)) } " *
                       "RB_INSTANCE replibuild_instance_1 = replibuild_force::pick_instance_1<double>(0);", text)
        @test occursin("RB_PICK_RETURNS(instance<Z...>::mc(&::ov::Box::get))", text)
        @test occursin("pick_val< const ::ov::Box&>().get(pick_val<Z>()...)), ::ov::Box, Z...>::mc(&::ov::Box::get)) } " *
                       "RB_INSTANCE replibuild_instance_2 = replibuild_force::pick_instance_2<>(0);", text)
        # Rows not picked are written as they were.
        @test occursin("\nRB_INSTANCE replibuild_instance_3 = &ov::f<int>;   // ov::f<int>\n", text)
        @test occursin("\nRB_INSTANCE replibuild_instance_4 = replibuild_force::instance<int>::m(&ov::h);   // ov::h(int)\n", text)
        # A picked row is still one line, traced like the others.
        rows = _IN._instance_row_of_line(text)
        @test sort!(collect(values(rows))) == [0, 1, 2, 3, 4]
        lines = split(text, '\n')
        for (line, r) in rows
            @test occursin("RB_INSTANCE replibuild_instance_$(r) = ", lines[line])
        end
        # An entry with no parameter list is never picked: `&name` is all it is.
        e = ("ov::f<int>", _IN._parse_instance_entry("ov::f<int>"))
        @test _IN._instance_line(3, e...; pick = :free) == "RB_INSTANCE replibuild_instance_3 = &ov::f<int>;   // ov::f<int>"

        # Which rows are tried that way: those whose address deduced no return type.
        @test _IN._address_deduction_failed("no matching function for call to 'm'")
        @test _IN._address_deduction_failed("/p/u.cpp:9:3: error: no matching function for call to 'mc'")
        @test !_IN._address_deduction_failed("no matching function for call to 'pick_instance_0'")
        @test !_IN._address_deduction_failed("no member named 'nosuch' in namespace 'ns'")
    end

    @testset "why a row named through a call did not compile, from the helper's second candidate" begin
        out = """
        /p/c/replibuild_instantiate_probe.cpp:40:300: error: no matching function for call to 'pick_instance_0'
        /p/c/replibuild_instantiate_probe.cpp:40:67: note: candidate template ignored: substitution failure [with Z = <int>]: no matching function for call to 'm'
        /p/c/replibuild_instantiate_probe.cpp:40:160: note: candidate template ignored: substitution failure [with Z = <int>]: no matching function for call to 'm'
        /p/c/replibuild_instantiate_probe.cpp:41:300: error: no matching function for call to 'pick_instance_1'
        /p/c/replibuild_instantiate_probe.cpp:41:160: note: candidate template ignored: substitution failure [with Z = <int, int>]: call to member function 'f' is ambiguous
        /p/c/replibuild_instantiate_probe.cpp:41:67: note: candidate template ignored: substitution failure [with Z = <int, int>]: no matching function for call to 'm'
        /p/lib.hpp:3:1: note: candidate template ignored: substitution failure: elsewhere
        """
        notes = _IN._pick_notes(out, "/p/c/replibuild_instantiate_probe.cpp")
        # The rightmost candidate is the call's; a conversion that found no
        # function of the stated type is said for a reader.
        @test notes == Dict(40 => "it reaches a function of another type",
                            41 => "call to member function 'f' is ambiguous")
        p = _IN._parse_instance_entry("ns::C::f(int)")
        m = _IN._instance_row_error("ns::C::f(int)", p, "no matching function for call to 'pick_instance_0'";
                                    note = notes[40])
        @test occursin("no overload of `ns::C::f` takes exactly (int) (a call with arguments of exactly those types: " *
                       "it reaches a function of another type)", m)
        @test occursin("`const` after its parameter list", m)
        # An ambiguity named in the call's note is not "more than one overload".
        m = _IN._instance_row_error("ns::C::f(int)", p, "no matching function for call to 'pick_instance_1'";
                                    note = notes[41])
        @test occursin("no overload of `ns::C::f` takes exactly (int) (a call with arguments of exactly those types: " *
                       "call to member function 'f' is ambiguous)", m)
    end

    @testset "what each row's constant holds, read off the IR" begin
        mktempdir() do dir
            ir = joinpath(dir, "u.ll")
            write(ir, """
            @_ZL21replibuild_instance_0 = internal constant ptr @_ZN4inst5twiceIdEET_S1_, align 8
            @_ZL21replibuild_instance_1 = internal constant { i64, i64 } { i64 ptrtoint (ptr @_ZNK4inst3Acc5applyIPFddEEEdT_d to i64), i64 0 }, align 8
            @_ZL21replibuild_instance_2 = internal constant { i64, i64 } { i64 1, i64 0 }, align 8
            @_ZL22replibuild_instance_10 = internal constant ptr @"_ZN4inst9outoflineEi", align 8
            @_ZL21replibuild_instance_3B5cxx11 = internal constant ptr @_ZN4inst5greetERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE, align 8
            @_ZL22replibuild_instance_11B5cxx11B3two = internal constant { i64, i64 } { i64 ptrtoint (ptr @_ZNK4inst3Box4nameB5cxx11Ev to i64), i64 0 }, align 8
            @_ZL21replibuild_instance_4B5cxx11 = internal constant { i64, i64 } { i64 17, i64 0 }, align 8
            @llvm.compiler.used = appending global [2 x ptr] [ptr @_ZL21replibuild_instance_0, ptr @_ZL21replibuild_instance_1], section "llvm.metadata"
            define linkonce_odr hidden noundef double @_ZN4inst5twiceIdEET_S1_(double noundef %0) #0 comdat {
            """)
            held = _IN._instance_symbols(ir)
            @test held[0] == ["_ZN4inst5twiceIdEET_S1_"]
            @test held[1] == ["_ZNK4inst3Acc5applyIPFddEEEdT_d"]
            @test held[2] == String[]                       # a virtual member: a vtable offset
            @test held[10] == ["_ZN4inst9outoflineEi"]
            # A constant whose type carries ABI tags (`std::string` under
            # libstdc++: `B5cxx11`) has them after its row number.
            @test held[3] == ["_ZN4inst5greetERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE"]
            @test held[11] == ["_ZNK4inst3Box4nameB5cxx11Ev"]
            @test held[4] == String[]                       # tagged and virtual: still nothing
            @test length(held) == 7
        end
    end

    @testset "a refused entry is told what is wrong and what to add" begin
        msg(e, err) = _IN._instance_row_error(e, _IN._parse_instance_entry(e), err)
        m = msg("ns::f<double>", "variable 'replibuild_instance_0' with type 'const auto' has incompatible initializer of type '<overloaded function type>'")
        @test occursin("names more than one overload: add the parameter list", m) && occursin("`ns::f<double>(…)`", m)
        m = msg("ns::C::get()", "no matching function for call to 'm'")
        @test occursin("no overload of `ns::C::get` takes exactly ()", m) && occursin("`const` after its parameter list", m)
        m = msg("ns::C::get() const", "no matching function for call to 'mc'")
        @test occursin("takes exactly () const", m) && !occursin("`const` after", m)
        m = msg("ns::C::C", "qualified reference to 'C' is a constructor name rather than a type in this context")
        @test occursin("is a constructor", m) && occursin("[types] records", m)
        @test occursin("is a destructor", msg("ns::C::~C", "taking the address of a destructor"))
        m = msg("ns::nosuch", "no member named 'nosuch' in namespace 'ns'")
        @test m == "does not compile: no member named 'nosuch' in namespace 'ns'"
    end

    # `std::make_shared<T, A...>` (spdlog) and a member of a library's own
    # `std::numeric_limits<T>` specialization (Boost.Multiprecision) were
    # compiled into the library and dropped by the standard-library screen
    # without a word (2026-12-12). An entry is API whatever its namespace.
    @testset "a symbol an entry names passes the standard-library screen, by symbol" begin
        make_shared = "_ZSt11make_sharedIN2sw6WidgetEJiEESt10shared_ptrINSt9enable_ifIXntsr8is_arrayIT_EE5valueES4_E4typeEEDpOT0_"
        limits_max = "_ZNSt14numeric_limitsIN1n1QEE3maxEv"
        other_std = "_ZNSt12__shared_ptrIN2sw6WidgetELN9__gnu_cxx12_Lock_policyE2EEC2Ev"
        api = Set([make_shared, limits_max])
        for s in (make_shared, limits_max, other_std)
            @test (s, _IN._is_stdlib_internal(s, "")) == (s, true)     # the screen as it was
            @test (s, _IN._stdlib_screened(s, "", Set{String}())) == (s, true)
        end
        @test !_IN._stdlib_screened(make_shared, "", api)
        @test !_IN._stdlib_screened(limits_max, "std::numeric_limits<n::Q>::max()", api)
        # Only the named symbols: the rest of the standard library stays out.
        @test _IN._stdlib_screened(other_std, "", api)
        @test !_IN._stdlib_screened("_ZN2sw4readESt10shared_ptrINS_6WidgetEE", "", Set{String}())
    end

    @testset "an entry the metadata cannot offer a wrapper is named, with the reason" begin
        entries = Dict("std::make_shared<sw::Widget, int>" => ["_ZSt11make_shared_A"],
                       "n::ok" => ["_ZN1n2okEv"],
                       "n::nodebug" => ["_ZN1n7nodebugEv"],
                       "n::gone" => ["_ZN1n4goneEv"])
        functions = Any[Dict("mangled" => "_ZSt11make_shared_A", "return_type_source" => "dwarf"),
                        Dict("mangled" => "_ZN1n2okEv", "return_type_source" => "dwarf"),
                        Dict("mangled" => "_ZN1n7nodebugEv", "return_type_source" => "inferred")]
        u = _IN._unbound_instances(entries, functions)
        @test first.(u) == ["n::gone", "n::nodebug"]
        @test occursin("the metadata has no function for it", u[1][2]) && occursin("_ZN1n4goneEv", u[1][2])
        @test occursin("no debug information describes", u[2][2])
        @test _IN._unbound_instances(Dict{String,Vector{String}}(), functions) == Tuple{String,String}[]
    end

    @testset "an entry the wrapper does not call is named at wrap, with the reason" begin
        W = RepliBuild.Wrapper
        text = """
        \"\"\"
        - Mangled symbol: `_ZN1n6refuseEv`
        \"\"\"
        function n_refuse()
            Base.error("refused")
        end
        function n_ccall()::Cint
            ccall((:_ZN1n5ccallEv, LIBRARY_PATH), Cint, (), )
        end
        function n_jit()
            RepliBuild.JITManager.invoke("_mlir_ciface__ZN1n3jitEv_thunk", Cint)
        end
        const _THUNK_SLOTS = ((_FPTR__ZN1n3aotEv, "_mlir_ciface__ZN1n3aotEv_thunk"),)
        f() = ccall((:thunk__ZN1n4virtEv, THUNKS_LIBRARY_PATH), Cvoid, ())
        """
        for s in ("_ZN1n5ccallEv", "_ZN1n3jitEv", "_ZN1n3aotEv", "_ZN1n4virtEv")
            @test (s, W._instance_called(text, s)) == (s, true)
        end
        @test !W._instance_called(text, "_ZN1n6refuseEv")
        @test !W._instance_called(text, "_ZN1n5ccall")         # a prefix of a called symbol is not it
        entries = Dict("n::ccall" => ["_ZN1n5ccallEv"], "n::refuse" => ["_ZN1n6refuseEv"],
                       "n::gone" => ["_ZN1n4goneEv"], "n::taken" => ["_ZN1n5takenEv"])
        functions = Any[Dict("mangled" => m) for m in ("_ZN1n5ccallEv", "_ZN1n6refuseEv", "_ZN1n5takenEv")]
        u = W._uncalled_instances(entries, text, functions)
        @test first.(u) == ["n::gone", "n::refuse", "n::taken"]
        @test occursin("metadata has no function", u[1][2])
        @test occursin("is a refusal", u[2][2])
        @test occursin("another C++ function took its Julia signature", u[3][2])
    end

    @testset "the unit is not a force TU: no -fno-inline, the fingerprint unchanged" begin
        @test _IN._is_instantiate_tu("/x/.replibuild_cache/replibuild_instantiate.cpp")
        @test !_IN._is_generated_force_tu("/x/.replibuild_cache/replibuild_instantiate.cpp")
        @test isempty(_IN._template_tu_compile_flags("/x/.replibuild_cache/replibuild_instantiate.cpp"))
    end
end
