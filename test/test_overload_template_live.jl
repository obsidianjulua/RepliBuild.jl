# =============================================================================
# A plain overload beside a function template, live (2026-12-12)
#
# C++ deduces nothing from the address of an overload set that holds a
# function template ([temp.deduct.call]), so a row that took `&C::f` through
# a helper deducing the return type named nothing: the forced unit skipped
# the member ("no matching function for call to 'm'"), and a [types]
# instantiate entry stopped the build. Such a row now names its function
# through a call with arguments of exactly the parameter types
# (`Compiler._pick_definition`). test_instantiate.jl and
# test_inline_methods.jl (unit) check the text; this builds
# test/overload_template_test (`ot::Meter`'s members for the forced unit,
# `ot::Box`'s and free functions for [types] instantiate, every one beside a
# template of its name, the library's own source calling none of them) with
# -fvisibility=hidden, and calls each through the wrapper from a child, where
# each template would give a value the probe tells apart.
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const OVERLOAD_TEMPLATE_DIR = joinpath(@__DIR__, "overload_template_test")

# The forced unit's members, by symbol: each is the plain overload.
const OT_FORCED = [
    "_ZN2ot5Meter3setEd",               # set(double)
    "_ZNK2ot5Meter6scaledEd",           # scaled(double) const
    "_ZN2ot5Meter2atEi",                # at(int)
    "_ZNK2ot5Meter2atEi",               # at(int) const
    "_ZN2ot5Meter5twiceEi",             # static twice(int)
    "_ZN2ot5MeterpLERKS0_",             # operator+=(const Meter&)
    "_ZNK2ot5Meter5wholeEv",            # const int whole() const
    "_ZNK2ot5Meter3getEv",              # control: no template beside it
]

# What the recipe names, and the symbol each one is.
const OT_ENTRIES = [
    "ot::Box::put(double)"                => "_ZN2ot3Box3putEd",
    "ot::Box::peek(int) const"            => "_ZNK2ot3Box4peekEi",
    "ot::Box::half(int)"                  => "_ZN2ot3Box4halfEi",
    "ot::Box::operator-=(const ot::Box&)" => "_ZN2ot3BoxmIERKS0_",
    "ot::triple(double)"                  => "_ZN2ot6tripleEd",
    "ot::operator<<(ot::Box&, int)"       => "_ZN2otlsERNS_3BoxEi",
    "ot::square(double)"                  => "_ZN2ot6squareIdEET_S1_",
]

if requires("a plain overload beside a function template, live", :libJLCS, :clangxx)
@testset "A plain overload beside a function template, live" begin
    toml_path = joinpath(OVERLOAD_TEMPLATE_DIR, "replibuild.toml")
    src = joinpath(OVERLOAD_TEMPLATE_DIR, "src", "ot.cpp")
    inc = joinpath(OVERLOAD_TEMPLATE_DIR, "include")
    md_path = joinpath(OVERLOAD_TEMPLATE_DIR, "julia", "compilation_metadata.json")
    wrapper = joinpath(OVERLOAD_TEMPLATE_DIR, "julia", "Overloadtemplate.jl")
    cache = joinpath(OVERLOAD_TEMPLATE_DIR, ".replibuild_cache")

    # Regenerated per build: it holds absolute, machine-local paths.
    function write_toml(entries::Vector{String})
        write(toml_path, """
        [project]
        name = "overloadtemplate"
        # escape_string on every interpolated path: TOML basic strings take escapes.
        root = "$(escape_string(OVERLOAD_TEMPLATE_DIR))"

        [compile]
        flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
        source_files = ["$(escape_string(src))"]
        include_dirs = ["$(escape_string(inc))"]
        visibility = "hidden"

        [link]
        enable_lto = false
        optimization_level = "2"

        [binary]
        type = "shared"

        [wrap]
        language = "cpp"

        [types]
        template_headers = ["ot/ot.hpp"]
        records = ["ot::Meter", "ot::Box"]
        instantiate = [$(join(repr.(entries), ", "))]

        [cache]
        enabled = false
        """)
    end
    function build_logged()
        mktemp() do path, io
            redirect_stdout(io) do
                RepliBuild.build(toml_path)
            end
            close(io)
            read(path, String)
        end
    end

    write_toml(first.(OT_ENTRIES))
    log = build_logged()
    md = RepliBuild._read_json(md_path)
    have = Set(String(f["mangled"]) for f in md["functions"])

    @testset "[types] instantiate names the plain overload, member or free" begin
        @test occursin("instantiate: $(length(OT_ENTRIES)) function(s) [types] instantiate names", log)
        @test sort(String.(RepliBuild._read_json(joinpath(cache, "replibuild_instantiate.json")))) ==
              sort(last.(OT_ENTRIES))
        text = read(joinpath(cache, "replibuild_instantiate.cpp"), String)
        # Each row is still one line, and those C++ names through a call
        # start with their helper.
        @test count("RB_INSTANCE replibuild_instance_", text) == length(OT_ENTRIES)
        @test occursin("RB_PICK_RETURNS(pick_exact<decltype(::ot::triple(pick_val<Z>()...)), pick_none, Z...>::m(&::ot::triple))", text)
        @test occursin("pick_exact<decltype(pick_val< const ::ot::Box&>().peek(pick_val<Z>()...)), ::ot::Box, Z...>::mc(&::ot::Box::peek)", text)
        for (e, s) in OT_ENTRIES
            @test (e, s in have) == (e, true)
        end
        # The helpers are not API.
        @test !any(f -> occursin("replibuild_force", String(get(f, "demangled", ""))), md["functions"])
    end

    @testset "the forced unit defines the plain member, and skips none" begin
        plan = md["inline_methods"]
        forced = Dict(String(f["symbol"]) => f for f in plan["forced"])
        for s in OT_FORCED
            @test (s, haskey(forced, s) && forced[s]["emitted"] == true) == (s, true)
            @test (s, s in have) == (s, true)
        end
        # The control is named as before; the others through a call.
        @test get(forced["_ZNK2ot5Meter3getEv"], "by_call", false) == false
        @test all(s -> get(forced[s], "by_call", false) == true, filter(!=("_ZNK2ot5Meter3getEv"), OT_FORCED))
        @test !any(s -> occursin("Meter", String(s["class"])), plan["skipped"])
        text = read(joinpath(cache, "replibuild_ctors.cpp"), String)
        @test occursin("RB_FORCE_MEMBER replibuild_member_", text) && occursin("pick_exact", text)
        @test count("RB_FORCE_MEMBER replibuild_member_", text) == length(forced)
    end

    @testset "called through the wrapper, from a child" begin
        RepliBuild.wrap(toml_path)
        r = run_isolated(`$(joinpath(OVERLOAD_TEMPLATE_DIR, "probe_overload_template.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        names = ["forced_member", "forced_const_member", "forced_const_twins", "forced_static_member",
                 "forced_operator", "forced_const_scalar_return", "instantiate_member",
                 "instantiate_const_member", "instantiate_static_member", "instantiate_operator",
                 "instantiate_free_function", "instantiate_free_operator", "instantiate_deduced_argument"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
        @test count(n -> haskey(v, n), names) == length(names)
    end

    @testset "an entry no function of the stated type answers is still a build error that names it" begin
        # A call with an `int*` reaches `put<int>(const int*)`, and one on an
        # object that is not const reaches `peek(int) const`: neither is a
        # function of the type the entry states, which is what C++ itself
        # says of `void (ot::Box::*)(int*) = &ot::Box::put;`. Never the
        # function the call reached.
        write_toml(["ot::triple(double)", "ot::Box::put(int*)", "ot::Box::peek(int)"])
        err = try
            redirect_stdout(devnull) do
                RepliBuild.build(toml_path)
            end
            nothing
        catch e
            sprint(showerror, e)
        end
        @test err !== nothing
        if err !== nothing
            @test occursin("[types] instantiate: 2 entries cannot be emitted", err)
            @test occursin("ot::Box::put(int*): no overload of `ot::Box::put` takes exactly (int*) " *
                           "(a call with arguments of exactly those types: it reaches a function of another type)", err)
            @test occursin("ot::Box::peek(int): no overload of `ot::Box::peek` takes exactly (int) " *
                           "(a call with arguments of exactly those types: it reaches a function of another type)", err)
            @test occursin("`const` after its parameter list", err)
            @test !occursin("ot::triple(double):", err)
        end
    end
end
end # requires
