#!/usr/bin/env julia
# test/test_underscore_names.jl — C++ names that differ only in underscores
# get one Julia name each (2026-12-12, the Hub's spdlog).
#
# The curated derivation collapses a run of underscores and strips trailing
# ones, so spdlog's public `logger::flush()` and its protected helper
# `logger::flush_()` were both `spdlog_logger_flush`, with one signature; the
# dedup kept the last in nm's collation, the helper, and the public name ran
# `flush_()` (no lock taken, nothing counted). `os::thread_id()` and
# `os::_thread_id()` likewise, eleven pairs in spdlog.
#
# The rule (`_function_name_plan`): in a group of functions with one curated
# name, where keeping each C++ spelling's own underscores tells them apart, a
# function whose spelling with its underscores kept IS the curated name keeps
# it, and every other takes that spelling. A function with no such sibling is
# named as before, byte for byte. Two different C++ names that still come out
# as one name and one signature: the one whose own spelling the name is (the
# fewest runs of punctuation in its qualified name) keeps it, a tie is bound
# by neither, and the wrap says so (`_refuse_shared_names!`). The name a function had before its own
# underscores were kept stays bound to it by a forwarder where nothing else
# has that signature (`_underscore_legacy_aliases`).
#
# No toolchain: the derivation and the plan on synthetic rows, the dedup on
# synthetic chunks, then both generators on synthetic metadata.
#
# Negative check: make `_keeps_own_underscores` answer `false` and every pair
# below shares one name again ("pairs" and both generator testsets fail);
# delete the `_refuse_shared_names!` call in `_dedup_method_chunks`, or make
# its keeper rule never find an owner, and "two C++ names one signature"
# fails; make `_underscore_legacy_aliases` return
# its input with no names and "earlier names" and the C generator's forwarder
# check fail.

using Test
using Libdl
using RepliBuild

const _US_W = RepliBuild.Wrapper
const _US_F = _US_W._julia_function_name

function _us_func(name, mangled; class = "", params = Any[], ret = ("int", "Cint"))
    member = !isempty(class)
    return Dict{String,Any}(
        "name" => name, "mangled" => mangled,
        "demangled" => member ? "$class::$name()" : "$name()",
        "class" => class, "is_method" => member, "is_vararg" => false, "is_noexcept" => false,
        "exported" => true,
        "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j) for (n, c, j) in params],
        "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))
end
_us_this(cls) = ("this", "$cls*", "Ptr{$cls}")

# The names a generator run gives `functions`, by symbol, as the loop asks.
function _us_names(functions; renames = Dict{String,String}())
    out = Dict{String,String}()
    (_, _) = _US_W.with_renames(renames) do
        _US_W.with_function_names(functions) do
            for f in functions
                (raw, _, _) = _US_W._function_raw_spelling(f)
                out[f["mangled"]] = _US_F(raw, f["mangled"])
            end
        end
    end
    return out
end

@testset "names that differ only in underscores" begin
    @testset "with no plan, the derivation is what it was" begin
        @test _US_F("us::Pump_flush_", "_ZN2us4Pump6flush_Ev") == "us_Pump_flush"
        @test _US_F("us__thread_id", "_ZN2us10_thread_idEv") == "us_thread_id"
        @test _US_F("lone_", "lone_") == "lone"
        @test _US_F("_x", "_x") == "_x"
    end

    @testset "the spelling with the C++ name's own underscores" begin
        k(s) = _US_W._kept_spelling(s, "")
        @test k("flush_") == "flush_"
        @test k("_thread_id") == "_thread_id"
        @test k("a__b") == "a__b"
        @test k("ns::_Tag") == "ns__Tag"                   # `::` beside a leading `_`
        @test k("log_<int>") == "log__int"                 # `<` after a trailing `_`
        @test k("log<int>") == "log_int"
        @test k("base_sink<std::mutex>") == "base_sink_std_mutex"   # the curated spelling
        @test k("Box<int, 2>") == "Box_int_2"
    end

    @testset "pairs" begin
        P = "us::Pump"
        fs = Any[
            _us_func("flush", "_ZN2us4Pump5flushEv"; class = P, params = [_us_this(P)]),
            _us_func("flush", "_ZN2us4Pump5flushEi"; class = P, params = [_us_this(P), ("by", "int", "Cint")]),
            _us_func("flush_", "_ZN2us4Pump6flush_Ev"; class = P, params = [_us_this(P)]),
            _us_func("flush_", "_ZN2us4Pump6flush_Ei"; class = P, params = [_us_this(P), ("by", "int", "Cint")]),
            _us_func("drain_", "_ZN2us4Pump6drain_Ev"; class = P, params = [_us_this(P)]),
            # three free functions told apart by leading underscores
            _us_func("thread_id", "_ZN2us9thread_idEv"; class = "us"),
            _us_func("_thread_id", "_ZN2us10_thread_idEv"; class = "us"),
            _us_func("__thread_id", "_ZN2us11__thread_idEv"; class = "us"),
            # three told apart by trailing ones
            _us_func("f", "_ZN2us1fEv"; class = "us"),
            _us_func("f_", "_ZN2us2f_Ev"; class = "us"),
            _us_func("f__", "_ZN2us3f__Ev"; class = "us"),
            # two with a trailing underscore and no plain sibling
            _us_func("g_", "_ZN2us2g_Ev"; class = "us"),
            _us_func("g__", "_ZN2us3g__Ev"; class = "us"),
            # C names
            _us_func("c_tick", "c_tick"), _us_func("c_tick_", "c_tick_"), _us_func("lone_", "lone_"),
            # a member `A::f_` and a free function `A_f`
            _us_func("f_", "_ZN1A2f_Ev"; class = "A", params = [_us_this("A")]),
            _us_func("A_f", "_Z3A_fv"),
            # a template's argument after a trailing underscore
            _us_func("log<int>", "_ZN2us1L3logIiEEvv"; class = "us::L", params = [_us_this("us::L")]),
            _us_func("log_<int>", "_ZN2us1L4log_IiEEvv"; class = "us::L", params = [_us_this("us::L")]),
            # a destructor of a class whose name has a leading underscore
            _us_func("~Tag", "_ZN4YAML3TagD1Ev"; class = "YAML::Tag", params = [_us_this("YAML::Tag")]),
            _us_func("~_Tag", "_ZN4YAML4_TagD1Ev"; class = "YAML::_Tag", params = [_us_this("YAML::_Tag")]),
        ]
        n = _us_names(fs)
        # the member and its helper, each with its overload
        @test n["_ZN2us4Pump5flushEv"] == n["_ZN2us4Pump5flushEi"] == "us_Pump_flush"
        @test n["_ZN2us4Pump6flush_Ev"] == n["_ZN2us4Pump6flush_Ei"] == "us_Pump_flush_"
        @test n["_ZN2us4Pump6drain_Ev"] == "us_Pump_drain"                 # no sibling
        @test n["_ZN2us9thread_idEv"] == "us_thread_id"
        @test n["_ZN2us10_thread_idEv"] == "us__thread_id"
        @test n["_ZN2us11__thread_idEv"] == "us___thread_id"
        @test (n["_ZN2us1fEv"], n["_ZN2us2f_Ev"], n["_ZN2us3f__Ev"]) == ("us_f", "us_f_", "us_f__")
        # neither is spelled `us_g`, so neither is it
        @test (n["_ZN2us2g_Ev"], n["_ZN2us3g__Ev"]) == ("us_g_", "us_g__")
        @test (n["c_tick"], n["c_tick_"], n["lone_"]) == ("c_tick", "c_tick_", "lone")
        @test (n["_Z3A_fv"], n["_ZN1A2f_Ev"]) == ("A_f", "A_f_")
        @test (n["_ZN2us1L3logIiEEvv"], n["_ZN2us1L4log_IiEEvv"]) == ("us_L_log_int", "us_L_log__int")
        @test (n["_ZN4YAML3TagD1Ev"], n["_ZN4YAML4_TagD1Ev"]) == ("YAML_Tag_destroy_Tag", "YAML__Tag_destroy__Tag")
        # one name per C++ spelling, whatever order the functions come in
        @test _us_names(reverse(fs)) == n
        @test _us_names(fs) == n
        # every name is a name Julia binds
        @test all(v -> Base.isidentifier(v), values(n))
        # and the plan leaves out what it does not rename
        plan = _US_W.with_function_names(() -> _US_W._NAME_PLAN[], fs)
        @test !("_ZN2us4Pump5flushEv" in plan.keep) && !("_ZN2us4Pump6drain_Ev" in plan.keep)
        @test "_ZN2us4Pump6flush_Ev" in plan.keep
        @test _US_W._NAME_PLAN[] === nothing                              # restored
    end

    @testset "a function with no sibling keeps its name byte for byte" begin
        fs = Any[_us_func("drain_", "_ZN2us4Pump6drain_Ev"; class = "us::Pump", params = [_us_this("us::Pump")]),
                 _us_func("__x", "_ZN2us3__xEv"; class = "us"), _us_func("lone_", "lone_"),
                 _us_func("operator()", "_ZN2us4PumpclEv"; class = "us::Pump", params = [_us_this("us::Pump")])]
        n = _us_names(fs)
        for f in fs
            (raw, _, _) = _US_W._function_raw_spelling(f)
            @test n[f["mangled"]] == _US_F(raw, f["mangled"])               # what no plan gives
        end
        @test n["_ZN2us3__xEv"] == "us_x" && n["lone_"] == "lone"
    end

    @testset "[wrap.rename] keys keep what they matched" begin
        P = "us::Pump"
        fs = Any[_us_func("flush", "_ZN2us4Pump5flushEv"; class = P, params = [_us_this(P)]),
                 _us_func("flush_", "_ZN2us4Pump6flush_Ev"; class = P, params = [_us_this(P)])]
        # a key on the name both shared still matches both, as before
        n = _us_names(fs; renames = Dict("us_Pump_flush" => "pump_flush"))
        @test n["_ZN2us4Pump5flushEv"] == n["_ZN2us4Pump6flush_Ev"] == "pump_flush"
        # a key on the new name matches the helper alone
        n = _us_names(fs; renames = Dict("us_Pump_flush_" => "pump_flush_helper"))
        @test (n["_ZN2us4Pump5flushEv"], n["_ZN2us4Pump6flush_Ev"]) == ("us_Pump_flush", "pump_flush_helper")
        # and a key on the symbol, as always
        n = _us_names(fs; renames = Dict("_ZN2us4Pump6flush_Ev" => "helper"))
        @test (n["_ZN2us4Pump5flushEv"], n["_ZN2us4Pump6flush_Ev"]) == ("us_Pump_flush", "helper")
    end

    @testset "two C++ names one signature: the one it spells keeps it" begin
        chunk(sym, name, sig) = "\"\"\"\n- Mangled symbol: `$sym`\n\"\"\"\nfunction $name($sig)\n    1\nend\n"
        @test _US_W._punctuation_runs("ns_f") == 0 && _US_W._punctuation_runs("ns::f") == 1
        @test _US_W._punctuation_runs("C::get_bool") == 1 && _US_W._punctuation_runs("C::get<bool>") == 3
        @test _US_W._punctuation_runs("a<b, c *>") == 3
        # `ns::f()` and a global `ns_f()`: one name, the underscores tell nothing
        fs = Any[_us_func("f", "_ZN2ns1fEv"; class = "ns"), _us_func("ns_f", "_Z4ns_fv"),
                 _us_func("g", "_ZN2ns1gEi"; class = "ns", params = [("x", "int", "Cint")]),
                 _us_func("g", "_ZN2ns1gEl"; class = "ns", params = [("x", "long", "Clong")]),
                 _us_func("get<bool>", "_ZN1C3getIbEEbv"; class = "C", params = [_us_this("C")]),
                 _us_func("get_bool", "_ZN1C8get_boolEv"; class = "C", params = [_us_this("C")]),
                 # a tie: `a::b_c` and `a_b::c`, one run of punctuation each
                 _us_func("b_c", "_ZN1a3b_cEv"; class = "a"), _us_func("c", "_ZN3a_b1cEv"; class = "a_b")]
        _US_W.with_function_names(fs) do
            n = Dict(f["mangled"] => _US_F(_US_W._function_raw_spelling(f)[1], f["mangled"]) for f in fs)
            @test n["_ZN2ns1fEv"] == n["_Z4ns_fv"] == "ns_f"
            @test n["_ZN1C3getIbEEbv"] == n["_ZN1C8get_boolEv"] == "C_get_bool"
            @test n["_ZN1a3b_cEv"] == n["_ZN3a_b1cEv"] == "a_b_c"
            other = chunk("_ZN2ns1hEv", "ns_h", "")
            # the global `ns_f` is the name's own spelling: it keeps it, in either order
            a = chunk("_ZN2ns1fEv", "ns_f", "")
            b = chunk("_Z4ns_fv", "ns_f", "")
            kept = @test_logs (:info, r"wrap: 1 Julia signature\(s\) kept by the C\+\+ function whose own spelling[\s\S]*ns_f\(\) is `ns_f`\n      left out: ns::f  _ZN2ns1fEv") match_mode = :any _US_W._dedup_method_chunks([a, other, b])
            @test kept == [other, b]
            @test _US_W._dedup_method_chunks([b, other, a]) == [b, other]
            # the member `get_bool` beside the instance `get<bool>`: the member keeps it
            gt = chunk("_ZN1C3getIbEEbv", "C_get_bool", "this::Any")
            gb = chunk("_ZN1C8get_boolEv", "C_get_bool", "this::Any")
            kept = @test_logs (:info, r"C_get_bool\(Any\) is `C::get_bool`\n      left out: C::get<bool>  _ZN1C3getIbEEbv") match_mode = :any _US_W._dedup_method_chunks([gb, gt])
            @test kept == [gb]
            # a tie: neither, and the refusal names both
            t1 = chunk("_ZN1a3b_cEv", "a_b_c", "")
            t2 = chunk("_ZN3a_b1cEv", "a_b_c", "")
            kept = @test_logs (:info, r"wrap: 1 Julia signature\(s\) bound by none[\s\S]*a::b_c  _ZN1a3b_cEv[\s\S]*a_b::c  _ZN3a_b1cEv") match_mode = :any _US_W._dedup_method_chunks([t1, other, t2])
            @test kept == [other]
            # with different signatures they are overloads, and both stay
            c = chunk("_Z4ns_fv", "ns_f", "x::Integer")
            @test _US_W._dedup_method_chunks([a, c]) == [a, c]
            # two overloads of one C++ name are still the dedup's (last kept)
            g1 = chunk("_ZN2ns1gEi", "ns_g", "x::Integer")
            g2 = chunk("_ZN2ns1gEl", "ns_g", "x::Integer")
            @test _US_W._dedup_method_chunks([g1, g2]) == [g2]
        end
        # a name a rename chose is the author's: not refused here
        (kept, _) = _US_W.with_renames(Dict("_Z4ns_fv" => "ns_f")) do
            _US_W.with_function_names(fs) do
                for f in fs
                    _US_F(_US_W._function_raw_spelling(f)[1], f["mangled"])
                end
                _US_W._dedup_method_chunks([chunk("_ZN2ns1fEv", "ns_f", ""), chunk("_Z4ns_fv", "ns_f", "")])
            end
        end
        @test length(kept) == 1
    end

    @testset "earlier names" begin
        doc(sym, name, sig, body) = "\"\"\"\n    $name($sig)\n\n- Mangled symbol: `$sym`\n\"\"\"\n" *
                                    "function $name($sig)::Cint\n    $body\nend\n"
        fs = Any[_us_func("f", "f"), _us_func("f_", "f_"),                         # one signature
                 _us_func("t", "t"), _us_func("t_", "t_"),                         # two signatures
                 _us_func("g_", "g_"), _us_func("g__", "g__"),                     # two helpers, no keeper
                 _us_func("_rb_new_X", "_rb_new_X_1"), _us_func("_rb_new_X_", "_rb_new_X_2"),
                 _us_func("s_", "s_"), _us_func("s", "s")]
        (out, renames) = _US_W.with_renames(Dict("s_" => "chosen")) do
            _US_W.with_function_names(fs) do
                n = Dict(f["mangled"] => _US_F(_US_W._function_raw_spelling(f)[1], f["mangled"]) for f in fs)
                plan = _US_W._NAME_PLAN[]
                @test plan.legacy == Dict("f_" => ("f_", "f"), "t_" => ("t_", "t"),
                                          "g_" => ("g_", "g"), "g__" => ("g__", "g"))   # not `_rb_`, not renamed
                chunks = [doc("f", n["f"], "", "1"), doc("f_", n["f_"], "", "2"),
                          doc("t", n["t"], "", "3"), doc("t_", n["t_"], "x::Integer", "4"),
                          doc("t_", n["t_"] * "_ptr", "x::Integer", "5") ,
                          doc("g_", n["g_"], "", "6"), doc("g__", n["g__"], "", "7")]
                # `t_`'s chunk defines `t_` and `t__ptr`: one chunk
                chunks = [chunks[1], chunks[2], chunks[3], chunks[4] * chunks[5], chunks[6], chunks[7]]
                @test_logs (:info, r"earlier name\(s\) bound by none[\s\S]*g\(\) — g_, g__") match_mode = :any begin
                    (out, names, pairs) = _US_W._underscore_legacy_aliases(chunks)
                    @test names == ["t", "t_ptr"] && pairs == ["t" => "t_"]
                    out
                end
            end
        end
        code = join(out)
        @test occursin("function t(x::Integer)\n    return t_(x)\nend", code)
        @test occursin("function t_ptr(x::Integer)\n    return t__ptr(x)\nend", code)
        @test occursin("The earlier name of `t_`", code)
        @test !occursin("return f_(", code)           # `f` is the keeper's signature
        @test !occursin("function g(", code)          # two helpers: neither
        @test allunique(_US_W._method_sig_keys(code))
        # the dispatch table: the earlier name takes the new name's tier and
        # kernel, at the place of the forwarder
        fwd(o, n) = "function $o(x::Integer)\n    return $n(x)\nend\n"
        (t, k) = _US_W._dispatch_facts(["function t_(x::Integer)::Cint\n    return _TIER1_t_(x)\nend\n" * fwd("t", "t_"),
                                         "function t()::Cint\n    ccall((:t, LIBRARY_PATH), Cint, ())\nend\n"];
                                        forwards = ["t" => "t_"])
        @test t["t_"] === :tier1 && t["t"] === :mixed && !haskey(k, "t")
        (t, k) = _US_W._dispatch_facts(["function t_(x::Integer)::Cint\n    return _TIER1_t_(x)\nend\n" * fwd("t", "t_")];
                                        forwards = ["t" => "t_"])
        @test t["t"] === :tier1 && k["t"] == "_TIER1_t_"
        # without `forwards`, a forwarder is a helper, as before
        (t, _) = _US_W._dispatch_facts([fwd("t", "t_")])
        @test !haskey(t, "t")
        # with no plan, nothing
        @test _US_W._underscore_legacy_aliases(["x"]) == (["x"], String[], Pair{String,String}[])
    end

    @testset "the C++ generator binds each to its own" begin
        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "usnames"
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
        P = "us::Pump"
        meta = Dict{String,Any}(
            "functions" => Any[
                _us_func("flush", "_ZN2us4Pump5flushEv"; class = P, params = [_us_this(P)]),
                _us_func("flush_", "_ZN2us4Pump6flush_Ev"; class = P, params = [_us_this(P)]),
                _us_func("drain_", "_ZN2us4Pump6drain_Ev"; class = P, params = [_us_this(P)]),
                _us_func("thread_id", "_ZN2us9thread_idEv"; class = "us"),
                _us_func("_thread_id", "_ZN2us10_thread_idEv"; class = "us"),
            ],
            "globals" => Dict{String,Any}(),
            "struct_definitions" => Dict{String,Any}(
                "Pump" => Dict{String,Any}("name" => "Pump", "kind" => "struct", "byte_size" => "0x4",
                    "members" => Any[Dict{String,Any}("name" => "v", "c_type" => "int", "julia_type" => "Cint",
                                                      "offset" => "0x0", "size" => 4)])),
            "record_abi" => Dict{String,Any}())
        code = redirect_stdout(devnull) do
            _US_W.generate_introspective_module_cpp(cfg, libref, meta, "Usnames", _US_W.create_type_registry(cfg), true)[1]
        end
        # Each name's body calls its own symbol.
        body(name) = (m = match(Regex("^function " * name * "\\([^\\n]*\\n(?:[^\\n]*\\n)*?end\$", "m"), code);
                      m === nothing ? "" : m.match)
        @test occursin("_ZN2us4Pump5flushEv", body("us_Pump_flush")) && !occursin("flush_", body("us_Pump_flush"))
        @test occursin("_ZN2us4Pump6flush_Ev", body("us_Pump_flush_"))
        @test occursin("_ZN2us9thread_idEv", body("us_thread_id"))
        @test occursin("_ZN2us10_thread_idEv", body("us__thread_id"))
        @test occursin("_ZN2us4Pump6drain_Ev", body("us_Pump_drain"))     # its name as before
        @test !occursin(r"^function us_Pump_drain_\("m, code)
        @test !occursin("return us_Pump_flush_(", code)        # the keeper's signature
        @test allunique(_US_W._method_sig_keys(code))
        ex = Meta.parseall(code)
        @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)
        @test _US_W._NAME_PLAN[] === nothing
    end

    @testset "the C generator binds each to its own" begin
        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "usnamesc"
        root = "$(escape_string(dir))"
        [link]
        enable_lto = false
        [wrap]
        language = "c"
        [types]
        strictness = "warn"
        allow_unknown_structs = true
        [cache]
        enabled = false
        """)
        cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
        libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
        meta = Dict{String,Any}(
            "functions" => Any[_us_func("tick", "tick"), _us_func("tick_", "tick_"), _us_func("lone_", "lone_"),
                               _us_func("tock", "tock"), _us_func("tock_", "tock_"; params = [("by", "int", "Cint")])],
            "globals" => Dict{String,Any}(), "struct_definitions" => Dict{String,Any}())
        code = redirect_stdout(devnull) do
            _US_W.generate_introspective_module_c(cfg, libref, meta, "UsnamesC", _US_W.create_type_registry(cfg), true)
        end
        code isa Tuple && (code = code[1])
        calls(name) = [String(m.captures[1]) for m in
                       eachmatch(Regex("^function " * name * "\\(\\)[\\s\\S]*?ccall\\(\\(:([A-Za-z_0-9]+),", "m"), code)]
        @test calls("tick") == ["tick"]
        @test calls("tick_") == ["tick_"]
        @test calls("lone") == ["lone_"]
        @test !occursin(r"^function lone_\("m, code)
        # another signature: the earlier name forwards, and is exported
        @test occursin(r"^function tock\(by::[^)]*\)\n    return tock_\(by\)\nend"m, code)
        @test occursin(r"^export .*\btock_?\b"m, code)
        @test occursin(r"^export .*\btock\b"m, code)
        @test !occursin("return tick_(", code)
        @test allunique(_US_W._method_sig_keys(code))
        ex = Meta.parseall(code)
        @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)
    end
end
