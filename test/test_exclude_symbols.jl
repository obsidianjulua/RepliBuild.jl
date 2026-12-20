# test_exclude_symbols.jl — `[wrap] exclude_symbols`
#
# The wrapper's surface is otherwise "every exported symbol the binary has", and
# for a library that links in GENERATED or vendored C++ that is the wrong set.
# llamacpp is the motivating case: enabling ggml's Vulkan backend adds 136
# generated translation units whose only contents are SPIR-V byte arrays —
# ~1,958 `matmul_*_data` / `matmul_*_len` globals in the largest one alone —
# plus the whole `vk::*Error` class family out of vulkan.hpp, vtables and
# non-virtual thunks included. None of it is API.
#
# Before this existed the only lever was `-fvisibility=hidden`, which is blunt
# and conditional: it works only if upstream annotated its exports AND the
# annotation macro is active in the build. ggml gates GGML_API behind
# `#ifdef GGML_SHARED`, so the flag alone hid llamacpp's ENTIRE public API —
# a 101 MB .so, a wrapper larger than the previous run, exit code 0, and an
# UndefVarError at the first call. `verify_wrap_surface` R1 now refuses that
# build; this filter removes the reason to reach for the flag in the first place.
#
# Pure Julia — no toolchain, no binary. Lives in runtests.jl.

using Test
using RepliBuild
using TOML

const W  = RepliBuild.Wrapper
const CM = RepliBuild.ConfigurationManager

@testset "[wrap] exclude_symbols" begin

    @testset "glob compilation" begin
        # `*` and `?` are the only wildcards.
        @test occursin(W._glob_to_regex("matmul_*"), "matmul_f32_data")
        @test occursin(W._glob_to_regex("matmul_*"), "matmul_")
        @test occursin(W._glob_to_regex("foo?"), "foo1")
        @test !occursin(W._glob_to_regex("foo?"), "foo")
        @test !occursin(W._glob_to_regex("foo?"), "foo12")

        # ANCHORED at both ends. A pattern names a whole symbol, so a short
        # pattern cannot silently take out a longer unrelated name.
        @test !occursin(W._glob_to_regex("vk"), "vkontakte_init")
        @test !occursin(W._glob_to_regex("matmul_"), "matmul_f32_data")

        # Every other metacharacter is a LITERAL. These are written against nm
        # output, where `(`, `+`, `.`, `<` and `[` are ordinary symbol text; if
        # the input were treated as a regex, `operator+` would compile to "one or
        # more `operator`" and match nothing, with no error to read.
        @test occursin(W._glob_to_regex("operator+"), "operator+")
        @test !occursin(W._glob_to_regex("operator+"), "operator++")
        @test occursin(W._glob_to_regex("std::vector<int>"), "std::vector<int>")
        @test !occursin(W._glob_to_regex("std::vector<int>"), "std::vector<long>")
        @test occursin(W._glob_to_regex("a.b"), "a.b")
        @test !occursin(W._glob_to_regex("a.b"), "axb")
        @test occursin(W._glob_to_regex("f(int)"), "f(int)")
        @test occursin(W._glob_to_regex("x[0]"), "x[0]")
        @test occursin(W._glob_to_regex("a|b"), "a|b")
        @test !occursin(W._glob_to_regex("a|b"), "a")
    end

    # A function is matched on any of its three spellings: which one a user can
    # actually see depends on the symbol. A C function is all three at once; a
    # C++ method is legible only demangled and addressable only mangled.
    _md() = Dict{String,Any}(
        "functions" => Any[
            Dict{String,Any}("name" => "llama_decode", "demangled" => "llama_decode",
                             "mangled" => "llama_decode"),
            Dict{String,Any}("name" => "~DeviceLostError",
                             "demangled" => "vk::DeviceLostError::~DeviceLostError()",
                             "mangled" => "_ZN2vk15DeviceLostErrorD2Ev"),
            Dict{String,Any}("name" => "ggml_init", "demangled" => "ggml_init",
                             "mangled" => "ggml_init"),
        ],
        "globals" => Dict{String,Any}("matmul_f32_data" => 1, "matmul_f32_len" => 2,
                                      "llama_max_devices" => 3),
        "function_count" => 3,
    )

    @testset "filters functions and globals" begin
        md = _md()
        r = W._apply_symbol_filter!(md, ["vk::*", "matmul_*"])

        @test r.functions_dropped == 1
        @test r.globals_dropped == 2
        @test isempty(r.unmatched)
        @test [f["name"] for f in md["functions"]] == ["llama_decode", "ggml_init"]
        @test sort(collect(keys(md["globals"]))) == ["llama_max_devices"]

        # function_count is what downstream reads for the empty-surface guard;
        # leaving it stale would make the guard compare against the pre-filter
        # number and never fire.
        @test md["function_count"] == length(md["functions"]) == 2
    end

    @testset "matches on mangled spelling too" begin
        md = _md()
        r = W._apply_symbol_filter!(md, ["_ZN2vk*"])
        @test r.functions_dropped == 1
        @test isempty(r.unmatched)
        @test !any(f -> f["name"] == "~DeviceLostError", md["functions"])
    end

    @testset "no patterns is a no-op" begin
        md = _md()
        r = W._apply_symbol_filter!(md, String[])
        @test r.functions_dropped == 0 && r.globals_dropped == 0
        @test length(md["functions"]) == 3
        @test length(md["globals"]) == 3
    end

    # A pattern matching nothing is the stale-filter failure: the symbol it named
    # was renamed or dropped upstream, or the glob was mistyped. Either way the
    # author believes something is excluded that is not, and the wrapper quietly
    # regrows a surface someone deliberately cut. The caller turns this into an
    # error; what is asserted here is that it is REPORTED rather than swallowed.
    @testset "stale patterns are reported" begin
        md = _md()
        r = W._apply_symbol_filter!(md, ["vk::*", "nope_*", "also_absent"])
        @test sort(r.unmatched) == ["also_absent", "nope_*"]
        @test r.functions_dropped == 1   # the live pattern still applied
    end

    # Hit counting must not short-circuit: if `matches` stopped at the first
    # pattern that fired, a broader glob listed earlier would make a narrower one
    # look stale purely because of ordering.
    @testset "overlapping patterns each count a hit" begin
        md = _md()
        r = W._apply_symbol_filter!(md, ["matmul_*", "matmul_f32_len"])
        @test isempty(r.unmatched)
        @test r.globals_dropped == 2
    end

    # A member defined in a class body is compiled only by the build's forced
    # unit, which skips one a pattern names: it is in neither the library nor
    # `functions`, and the pattern that dropped it still matched (tomlplusplus's
    # `path::begin*` was refused as "matched nothing", 2026-12-12). The build
    # writes what it matched on the plan's skipped row (`excluded`).
    @testset "what the build left out for a pattern counts as matched" begin
        C = RepliBuild.Compiler
        ctor = Dict{String,Any}("class" => "Pt", "symbol" => "_ZN2ex2PtC4Eii", "reason" => "dropped by [wrap] exclude_symbols",
                                "excluded" => C._excluded_spellings(["_ZN2ex2PtC1Eii", "_ZN2ex2PtC2Eii"], "ex::Pt::Pt(int, int)"))
        member = Dict{String,Any}("class" => "Bag", "symbol" => "_ZNK2ex3Bag6cbeginEv",
                                  "reason" => "dropped by [wrap] exclude_symbols",
                                  "excluded" => C._excluded_spellings(["_ZNK2ex3Bag6cbeginEv"], "ex::Bag::cbegin() const"))
        @test member["excluded"] == ["_ZNK2ex3Bag6cbeginEv", "ex::Bag::cbegin() const", "cbegin"]
        other = Dict{String,Any}("class" => "Q", "symbol" => "_ZN2ex1QC4Ev", "reason" => "private")
        withplans() = merge(_md(), Dict{String,Any}(
            "inline_constructors" => Dict{String,Any}("forced" => Any[], "skipped" => Any[ctor, other]),
            "inline_methods" => Dict{String,Any}("forced" => Any[], "skipped" => Any[member])))
        md = withplans()
        r = W._apply_symbol_filter!(md, ["ex::Bag::cbegin*", "ex::Pt::Pt*", "_ZN2ex2PtC2Eii", "vk::*"])
        @test isempty(r.unmatched)
        # Nothing more is dropped: the rows were never functions.
        @test r.functions_dropped == 1 && length(md["functions"]) == 2
        # Every spelling of one row counts, so a second pattern on it is no
        # stale one (no short-circuit across spellings).
        r = W._apply_symbol_filter!(withplans(), ["cbegin", "_ZNK2ex3Bag6cbeginEv"])
        @test isempty(r.unmatched)
        # A row skipped for another reason, and a pattern matching nothing at
        # any stage, are still unmatched.
        r = W._apply_symbol_filter!(withplans(), ["ex::Q::Q*", "ex::Bag::cbegin*", "nowhere_*"])
        @test sort(r.unmatched) == ["ex::Q::Q*", "nowhere_*"]
        # Metadata without the plans (C, an older build) counts as before.
        r = W._apply_symbol_filter!(_md(), ["ex::Bag::cbegin*"])
        @test r.unmatched == ["ex::Bag::cbegin*"]
    end

    # The build writes `excluded` on exactly the rows a pattern dropped.
    @testset "the plans record what a pattern dropped" begin
        C = RepliBuild.Compiler
        sd = Dict{String,Any}("Bag" => Dict{String,Any}("kind" => "class", "byte_size" => 8, "members" => Any[],
                                                        "scope" => "ex", "decl_files" => ["/src/ex/include/ex.h"]))
        mrow(sym) = Dict{String,Any}("symbol" => sym, "accessibility" => "public", "deleted" => false,
                                     "artificial" => false, "virtual" => false)
        ra = Dict{String,Any}("Bag" => Dict{String,Any}(
            "methods" => [mrow("_ZNK2ex3Bag6cbeginEv"), mrow("_ZNK2ex3Bag4lastEv")],
            "constructors" => [mrow("_ZN2ex3BagC4Ei"), mrow("_ZN2ex3BagC4Ev")]))
        mp = C._inline_method_plan(sd, ra, Any[], ["ex::Bag::cbegin*"])
        @test [f["symbol"] for f in mp["forced"]] == ["_ZNK2ex3Bag4lastEv"]
        @test [(s["symbol"], s["excluded"]) for s in mp["skipped"]] ==
              [("_ZNK2ex3Bag6cbeginEv", ["_ZNK2ex3Bag6cbeginEv", "ex::Bag::cbegin() const", "cbegin"])]
        cp = C._inline_constructor_plan(sd, ra, Any[], ["ex::Bag::Bag(int)"])
        @test [f["symbol"] for f in cp["forced"]] == ["_ZN2ex3BagC4Ev"]
        @test [(s["symbol"], s["excluded"]) for s in cp["skipped"]] ==
              [("_ZN2ex3BagC4Ei", ["_ZN2ex3BagC1Ei", "_ZN2ex3BagC2Ei", "_ZN2ex3BagC3Ei", "ex::Bag::Bag(int)", "Bag"])]
        # No pattern: no row carries the key.
        @test !any(s -> haskey(s, "excluded"), C._inline_method_plan(sd, ra, Any[], String[])["skipped"])
    end

    # A function template's symbol carries its return type (the Itanium ABI
    # writes it for a template instance and for no other function), and a
    # demangler prints it in front of the name. A pattern is matched against
    # the function's OWN signature (`Compiler._own_signature`): matched against
    # the printed text, `ns::detail::*` also took every function that RETURNS a
    # type of that namespace (the Hub's boostmath lost `cyl_bessel_j`,
    # `cyl_bessel_k` and `cyl_neumann` to it), and the namespace's own function
    # templates needed a second pattern for the return type in front (earcut's
    # `"* mapbox::detail::*"`). 2026-12-19.
    @testset "a pattern is matched on the function's own name, never its return type" begin
        C = RepliBuild.Compiler
        api   = "ns::detail::traits<double, double>::type ns::bessel<double, double>(double, double)"
        fill_ = "void ns::detail::Pool<unsigned int>::fill<std::vector<int, std::allocator<int> > >(std::vector<int, std::allocator<int> > const&)"
        call  = "void ns::detail::Pool<unsigned int>::operator()<int>(int const&)"
        link  = "ns::detail::Node* ns::detail::Pool<unsigned int>::link<int>(int)"
        plain = "ns::detail::helper(int)"
        keep  = "ns::keep(int)"

        @testset "the cut" begin
            @test C._own_signature(api)   == "ns::bessel<double, double>(double, double)"
            @test C._own_signature(fill_) == "ns::detail::Pool<unsigned int>::fill<std::vector<int, std::allocator<int> > >(std::vector<int, std::allocator<int> > const&)"
            @test C._own_signature(call)  == "ns::detail::Pool<unsigned int>::operator()<int>(int const&)"
            @test C._own_signature(link)  == "ns::detail::Pool<unsigned int>::link<int>(int)"
            @test C._own_signature("bool geo::V::operator< <int>(int const&) const") == "geo::V::operator< <int>(int const&) const"
            @test C._own_signature("void foo()::Bar::baz<int>()") == "foo()::Bar::baz<int>()"
            @test C._own_signature("decltype ({parm#1}(0)) fmt::v12::loc_value::visit<fmt::v12::detail::loc_writer<char> >(fmt::v12::detail::loc_writer<char>&&)") ==
                  "fmt::v12::loc_value::visit<fmt::v12::detail::loc_writer<char> >(fmt::v12::detail::loc_writer<char>&&)"
            @test C._own_signature("std::enable_if<std::is_integral<unsigned int>::value, bool>::type ns::check<unsigned int>(unsigned int)") ==
                  "ns::check<unsigned int>(unsigned int)"
            # Nothing to cut: an ordinary function, an operator whose name has
            # a space of its own, a scope in parentheses, a local entity, text
            # with no parameter list.
            unchanged = [plain, keep, "llama_decode", "vk::DeviceLostError::~DeviceLostError()",
                         "ex::Bag::cbegin() const", "geo::V::operator bool() const",
                         "ns::C::operator new(unsigned long)", "ns::(anonymous namespace)::f(int)",
                         "ns::write<int>(int)::{lambda(int)#1}::operator()(int) const",
                         "ns::Conv::operator ns::detail::View<int><int>() const", "vtable for ns::C"]
            checked = 0
            for s in unchanged
                @test C._own_signature(s) == s
                checked += 1
            end
            @test checked == length(unchanged) == 11
        end

        row(name, dem, man) = Dict{String,Any}("name" => name, "demangled" => dem, "mangled" => man)
        rows() = Any[row("bessel<double, double>", api, "_ZN2ns6besselIddEENS_6detail6traitsIT_T0_E4typeES3_S4_"),
                     row("fill<std::vector<int, std::allocator<int> > >", fill_, "_ZN2ns6detail4PoolIjE4fillISt6vectorIiSaIiEEEEvRKT_"),
                     row("operator()<int>", call, "_ZN2ns6detail4PoolIjEclIiEEvRKT_"),
                     row("link<int>", link, "_ZN2ns6detail4PoolIjE4linkIiEEPNS0_4NodeET_"),
                     row("helper", plain, "_ZN2ns6detail6helperEi"),
                     row("keep", keep, "_ZN2ns4keepEi")]
        md() = Dict{String,Any}("functions" => rows(), "globals" => Dict{String,Any}(), "function_count" => 6)

        @testset "wrap: a namespace pattern takes the namespace, templates included, and nothing else" begin
            m = md()
            r = W._apply_symbol_filter!(m, ["ns::detail::*"])
            @test r.functions_dropped == 4
            @test isempty(r.unmatched) && isempty(r.return_type_only)
            # The public template that returns `ns::detail::traits<…>::type` stays.
            @test [f["demangled"] for f in m["functions"]] == [api, keep]
            # Its own name is what a pattern for it is written against.
            m = md()
            r = W._apply_symbol_filter!(m, ["ns::bessel<*"])
            @test r.functions_dropped == 1 && isempty(r.unmatched)
            @test !any(f -> f["demangled"] == api, m["functions"])
        end

        @testset "a pattern for the return type in front matches nothing, and is reported as that" begin
            m = md()
            r = W._apply_symbol_filter!(m, ["ns::detail::*", "void ns::detail::*", "ns::detail::traits<*"])
            @test r.functions_dropped == 4
            @test r.unmatched == ["void ns::detail::*", "ns::detail::traits<*"]
            @test r.return_type_only == ["void ns::detail::*", "ns::detail::traits<*"]
            note = W._return_type_pattern_note(r.return_type_only)
            @test occursin("2 of them matched only the return type", note)
            @test occursin("void ns::detail::*", note) && occursin("ns::detail::traits<*", note)
            # A pattern that never matched anything is stale, not this.
            r = W._apply_symbol_filter!(md(), ["nope_*"])
            @test r.unmatched == ["nope_*"] && isempty(r.return_type_only)
            @test W._return_type_pattern_note(String[]) == ""
            # No patterns: the same fields.
            @test W._apply_symbol_filter!(md(), String[]).return_type_only == String[]
        end

        @testset "the build asks the same question" begin
            syms = [Dict{String,Any}("mangled" => f["mangled"], "demangled" => f["demangled"]) for f in rows()]
            exported = Set{String}(String(s["mangled"]) for s in syms)
            kept = C._without_excluded_symbols(exported, syms, ["ns::detail::*"])
            @test kept == Set(["_ZN2ns6besselIddEENS_6detail6traitsIT_T0_E4typeES3_S4_", "_ZN2ns4keepEi"])
            # The return type in front is no spelling of the function.
            @test C._without_excluded_symbols(exported, syms, ["void ns::detail::*"]) == exported
            # A forced row records the own signature, so wrap counts the same pattern.
            @test C._excluded_spellings(["_Zx"], link) == ["_Zx", "ns::detail::Pool<unsigned int>::link<int>(int)", "link<int>"]
        end

        @testset "metadata built before lists the printed spelling on a skipped row" begin
            # Wrap cuts it the same way, so the pattern that dropped the row
            # still counts and one for its return type does not.
            old = Dict{String,Any}("class" => "Pool<unsigned int>", "symbol" => "_Zx", "reason" => "dropped by [wrap] exclude_symbols",
                                   "excluded" => ["_Zx", link, "link<int>"])
            with() = merge(md(), Dict{String,Any}("inline_methods" => Dict{String,Any}("forced" => Any[], "skipped" => Any[old])))
            r = W._apply_symbol_filter!(with(), ["ns::detail::Pool<unsigned int>::link*"])
            @test isempty(r.unmatched)
            m = with(); m["functions"] = Any[row("keep", keep, "_ZN2ns4keepEi")]
            r = W._apply_symbol_filter!(m, ["ns::keep*", "ns::detail::Node*"])
            @test r.unmatched == ["ns::detail::Node*"]
        end
    end

    @testset "config parse and round-trip" begin
        mktempdir() do dir
            toml = joinpath(dir, "replibuild.toml")
            write(toml, """
            [project]
            name = "xs"
            root = "."

            [wrap]
            language = "cpp"
            exclude_symbols = ["matmul_*", "vk::*"]
            """)
            cfg = CM.load_config(toml)
            @test cfg.wrap.exclude_symbols == ["matmul_*", "vk::*"]

            # Round-trip: save_config rewrites config.config_file in place. A
            # filter that does not survive that is silently dropped the next time
            # anything regenerates the manifest.
            CM.save_config(cfg)
            @test TOML.parsefile(toml)["wrap"]["exclude_symbols"] == ["matmul_*", "vk::*"]
            @test CM.load_config(toml).wrap.exclude_symbols == ["matmul_*", "vk::*"]
        end
    end

    @testset "absent key defaults to empty" begin
        mktempdir() do dir
            toml = joinpath(dir, "replibuild.toml")
            write(toml, """
            [project]
            name = "xs"
            root = "."

            [wrap]
            language = "c"
            """)
            cfg = CM.load_config(toml)
            @test cfg.wrap.exclude_symbols == String[]
            # An absent filter must not appear in the serialized form either —
            # an empty `exclude_symbols = []` in every generated manifest is noise.
            CM.save_config(cfg)
            @test !haskey(get(TOML.parsefile(toml), "wrap", Dict()), "exclude_symbols")
        end
    end
end
