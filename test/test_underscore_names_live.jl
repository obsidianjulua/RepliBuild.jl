#!/usr/bin/env julia
# test/test_underscore_names_live.jl — C++ names that differ only in
# underscores, built, wrapped and called (2026-12-12).
#
# The curated name derivation collapses `__` and strips a trailing `_`, so
# spdlog's public `logger::flush()` and its protected helper `logger::flush_()`
# were one Julia name and one signature; the dedup kept the helper (it sorts
# last), and `spdlog_logger_flush(l)` ran `flush_()`. The same for
# `os::thread_id()` beside `os::_thread_id()`.
#
# The fixture's `us::Pump` has the member pair with an overload each,
# `us::thread_id` has two siblings told apart by leading underscores, a class a
# factory makes has the pair as method proxies, `c_tick()`/`c_tick_(int)` are a
# C linkage pair of different signatures, `label()`/`label_(int)` return C
# strings (so each has a `_ptr` sibling), `g_`/`g__` have no plain sibling,
# `get<bool>()` and `get_bool()` are both `us_get_bool` (the name is the one
# its spelling makes: `get_bool`'s),
# and `drain_`/`lone_` have none at all. Every function returns a value that
# says which one ran; the probe calls them in a child.
#
# The name a helper shared before keeps working where it is not ambiguous: a
# forwarder under the old name (`_underscore_legacy_aliases`), left out where
# the keeper has the signature (`flush`) or another helper's forwarder does
# (`g_`/`g__`).
#
# Negative checks: make `_keeps_own_underscores` answer `false` and wrap again:
# each pair is one name, the `bound` testset fails and every probe case of a
# pair fails (the public name runs the helper, or the helper has no name).
# Make `_underscore_legacy_aliases` return its input with no names: the
# "earlier names" testset and the probe's `earlier_names` case fail. Make the
# keeper rule in `_refuse_shared_names!` find no owner: `us_get_bool` is bound
# by neither and the `get_bool` cases fail.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const USL_DIR = joinpath(@__DIR__, "underscore_names_test")

if requires("names that differ only in underscores, live", :libJLCS, :clangxx)
@testset "names that differ only in underscores, live" begin
    toml_path = joinpath(USL_DIR, "replibuild.toml")
    write(toml_path, """
    [project]
    name = "usnames"
    root = "$(escape_string(USL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC"]
    source_files = ["$(escape_string(joinpath(USL_DIR, "src", "pump.cpp")))"]

    [link]
    enable_lto = false
    optimization_level = "0"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [types]
    strictness = "warn"
    allow_unknown_structs = true

    [cache]
    enabled = false
    """)
    RepliBuild.build(toml_path)
    wrapper = RepliBuild.wrap(toml_path)
    @test isfile(wrapper)

    code = read(wrapper, String)
    meta = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    symbols = Set{String}(String(f["mangled"]) for f in meta["functions"])
    # The mangled symbol each Julia name's methods document, in order.
    function bound(name)
        out = String[]
        for m in eachmatch(r"Mangled symbol: `([^`]+)`[\s\S]*?\n(?:function|const) ([A-Za-z_][A-Za-z0-9_!]*)[(\s]", code)
            m.captures[2] == name && push!(out, String(m.captures[1]))
        end
        return sort!(out)
    end

    @testset "the library has every function" begin
        for s in ("_ZN2us4Pump5flushEv", "_ZN2us4Pump5flushEi", "_ZN2us4Pump6flush_Ev", "_ZN2us4Pump6flush_Ei",
                  "_ZN2us9thread_idEv", "_ZN2us10_thread_idEv", "_ZN2us11__thread_idEv",
                  "_ZN2us4Pump6drain_Ev", "_ZN2us5lone_Ev", "_ZN5Valve4ventEv", "_ZN5Valve5vent_Ev",
                  "_ZN2us2g_Ev", "_ZN2us3g__Ev", "_ZN2us5labelEv", "_ZN2us6label_Ei",
                  "_ZN2us3getIbEEiv", "_ZN2us8get_boolEv",
                  "c_tick", "c_tick_")
            @test (s, s in symbols) == (s, true)
        end
    end

    @testset "each name is bound to its own C++ function" begin
        @test bound("us_Pump_flush") == ["_ZN2us4Pump5flushEi", "_ZN2us4Pump5flushEv"]
        @test bound("us_Pump_flush_") == ["_ZN2us4Pump6flush_Ei", "_ZN2us4Pump6flush_Ev"]
        @test bound("us_thread_id") == ["_ZN2us9thread_idEv"]
        @test bound("us__thread_id") == ["_ZN2us10_thread_idEv"]
        @test bound("us___thread_id") == ["_ZN2us11__thread_idEv"]
        @test bound("c_tick") == ["c_tick"]
        @test bound("c_tick_") == ["c_tick_"]
        @test bound("Valve_vent") == ["_ZN5Valve4ventEv"]
        @test bound("Valve_vent_") == ["_ZN5Valve5vent_Ev"]
        # one name, one signature, two C++ names: the one it spells keeps it
        @test bound("us_get_bool") == ["_ZN2us8get_boolEv"]
        # and the factory class's method proxies, by their short names
        @test occursin(r"^vent\(obj::Valve\) = .*Valve_vent\(obj\.handle\)"m, code)
        @test occursin(r"^vent_\(obj::Valve\) = .*Valve_vent_\(obj\.handle\)"m, code)
    end

    @testset "a name with no sibling is the name it always was" begin
        @test bound("us_Pump_drain") == ["_ZN2us4Pump6drain_Ev"]
        @test bound("us_lone") == ["_ZN2us5lone_Ev"]
        @test isempty(bound("us_Pump_drain_")) && isempty(bound("us_lone_"))
    end

    @testset "earlier names, where they are not ambiguous" begin
        heads(name) = sort!([String(m.captures[1]) for m in
                             eachmatch(Regex("^function " * name * "\\(([^\\n]*?)\\)(?:::[^\\n]*)?\$", "m"), code)])
        # another signature: the old name forwards to the helper
        @test occursin(r"^function c_tick\(by::[^)]*\)\n    return c_tick_\(by\)\nend"m, code)
        @test occursin("The earlier name of `c_tick_`", code)
        @test occursin(r"^function us_label\(n::[^)]*\)\n    return us_label_\(n\)"m, code)
        @test occursin(r"^function us_label_ptr\(n::[^)]*\)\n    return us_label__ptr\(n\)"m, code)
        # the keeper has the signature: no forwarder
        @test !occursin(r"return us_Pump_flush_\("m, code)
        @test !occursin(r"return us__thread_id\("m, code)
        @test !occursin(r"return Valve_vent_\("m, code)
        # two helpers' forwarders on one signature: neither
        @test isempty(heads("us_g"))
        @test occursin(r"^export .*\bc_tick\b"m, code)
    end

    @testset "nothing is defined twice" begin
        @test allunique(RepliBuild.Wrapper._method_sig_keys(code))
    end

    @testset "called from Julia" begin
        r = run_isolated(`$(joinpath(USL_DIR, "probe_underscore_names.jl")) $wrapper`; timeout = 900)
        v = probe_verdicts(r.output)
        (r.ok && haskey(v, "PROBE_DONE")) || println(stderr, r.output)
        cases = ["member_and_helper", "member_and_helper_overloads", "leading_underscores",
                 "c_linkage_pair", "method_proxies", "no_sibling_keeps_its_name", "earlier_names",
                 "spelled_name_keeps_it"]
        for c in cases
            @test (c, get(v, c, "no PROBE line")) == (c, "PASS")
        end
        @test count(k -> k != "PROBE_DONE", collect(keys(v))) == length(cases)
    end
end
end # requires
