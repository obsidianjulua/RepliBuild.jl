# =============================================================================
# A C++ class's virtual functions implemented in Julia, live (2026-12-23)
#
# The rules of test_virtual_overrides.jl, on a library: virtual_override_test
# is built and wrapped, and its probe (probe.jl) implements the library's
# classes in Julia and has the library call them, in a child.
#
#   * what the build's compiler said of each class: which functions, what their
#     calls carry, and the classes and functions refused, each with a reason;
#   * the library's own functions, classes and globals are the ones it had:
#     what clang emits because a subclass was derived is not its API;
#   * called at once, from a stored pointer, from a thread of the library's
#     while Julia waits and while Julia collects; numbers, a struct by address,
#     an enum, text both ways; const and overloaded functions, two bases, a
#     virtual base, a covariant return, constructor arguments and defaults;
#   * a function Julia did not give runs the class's own version, a pure one is
#     an error that says so;
#   * a Julia error comes back as itself, through C++ or, where C++ cannot
#     throw (a noexcept function, a library thread), from the running call;
#   * an object given to a `std::shared_ptr` or a `std::unique_ptr` lives as long
#     as its last owner, wherever that one goes; an override calls the class's
#     own version of the function;
#   * the Julia functions are let go of once, when the C++ object is destroyed,
#     by Julia's collector, by release!, or by the library.
#
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const VOL_DIR = joinpath(@__DIR__, "virtual_override_test")

if requires("virtual functions implemented in Julia, live", :libJLCS, :clangxx)
@testset "Virtual functions implemented in Julia, live" begin
    toml_path = joinpath(VOL_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "vo"
    root = "$(escape_string(VOL_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(VOL_DIR, "src", "vo.cpp")))"]

    [link]
    enable_lto = false
    optimization_level = "0"
    libraries = ["pthread"]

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
    over = meta["overrides"]
    classes = Dict(c["class"] => c for c in over["classes"])
    c_of(x) = RepliBuild.CxxFunctions.c_type(Int(x[1]), Int(x[2]))

    @testset "what the compiler said" begin
        @test sort!(collect(keys(classes))) == ["Counted", "Gadget", "Job", "Leaf", "Listener", "Partly", "PartlyFixed", "Plain",
                                                "Reader", "Root", "Stream", "Tracked", "Writer"]
        T = RepliBuild.CxxFunctions.TEXT
        shape(m) = (m["name"], m["pure"], m["throws"], c_of(m["ret"]), String[c_of(a) for a in m["args"]])
        @test sort!(map(shape, classes["Listener"]["methods"])) == [
            ("onData", true, true, "Int32", ["Ptr{Cvoid}", "UInt8"]), ("onQuiet", false, false, "Int32", ["Int32"]),
            ("onText", false, true, T, [T]), ("onValue", true, true, "Cvoid", ["Int32"])]
        # One entry per signature, const and not; the base's for what is inherited.
        @test sort!([(m["name"], m["const"], c_of(m["ret"])) for m in classes["Tracked"]["methods"]]) ==
              [("peek", false, "Int32"), ("peek", true, "Int32"), ("scale", false, "Cdouble"), ("scale", false, "Int32"), ("weight", true, "Int32")]
        @test sort!([m["decl"] for m in classes["Stream"]["methods"]]) == ["vo::Reader", "vo::Writer"]
        @test sort!([length(f["parameters"]) for f in classes["Job"]["ctors"]]) == [1, 2]
        @test !classes["Plain"]["ends_any"] && classes["Tracked"]["ends_any"]
        # Refused, each for its own reason.
        why = Dict(s["class"] => s["reason"] for s in over["skipped"])
        @test sort!(collect(keys(why))) == ["Hidden", "Locked", "Maker", "Sealed"]
        @test occursin("marked 'final'", why["Sealed"])
        @test why["Maker"] == "its pure virtual `vo::Maker::make()` cannot be a Julia function: it returns a class or union by value"
        @test occursin("private member", why["Hidden"]) && occursin("vo::Hidden::secret()", why["Hidden"])
        @test occursin("no constructor", why["Locked"]) && occursin("private", why["Locked"])
        left(c) = Dict(l["function"] => l["reason"] for l in classes[c]["left"])
        @test left("Partly") == Dict("vo::Partly::big()" => "it returns a class or union by value")
        @test occursin("'final' function", left("PartlyFixed")["vo::PartlyFixed::sealed()"])
        # The smart pointers the library takes, to the class or a base of it.
        sh, un = "std::shared_ptr<vo::Listener>", "std::unique_ptr<vo::Listener, std::default_delete<vo::Listener> >"
        smart(c) = [s["type"] for s in classes[c]["smart"]]
        @test (smart("Listener"), smart("Counted"), smart("Tracked"), smart("Plain")) == ([sh, un], [sh, un], [], ["std::shared_ptr<vo::Plain>"])
        @test occursin("destructor is not virtual", only(classes["Plain"]["smart_left"])["reason"])
        # The class's own version, for every function that is not pure.
        @test all(m -> haskey(m, "base") != m["pure"], [m for c in values(classes) for m in c["methods"]])
    end

    @testset "the library's surface is its own" begin
        # `Listener`'s inline functions, destructors and vtable exist in the
        # library only because a subclass was derived.
        symbols = Set(f["mangled"] for f in meta["functions"])
        @test !any(s -> occursin("onText", s) || occursin("8ListenerD", s), symbols)
        @test !any(k -> occursin("replibuild_over", k) || k == "_ZTVN2vo8ListenerE", keys(meta["globals"]))
        @test !any(k -> occursin("dir_", k) || occursin("over_", k), keys(meta["struct_definitions"]))
        # A typedef is filed under its bare name: none of the unit's own, and no
        # name its text says `noexcept` of, is taken for the library's.
        @test !any(k -> k in ("CR", "entry", "how", "codes", "ret"), keys(meta["typedef_table"]))
        @test !any(startswith("over_"), keys(meta["typedef_table"]))
        @test isempty(f["mangled"] for f in meta["functions"] if get(f, "is_noexcept", false) == true && f["name"] in ("peek", "weight", "scale"))
        ours = filter(s -> occursin("replibuild_over", s), symbols)
        @test length(ours) == sum(length(c["ctors"]) + count(m -> haskey(m, "base"), c["methods"]) for c in values(classes))
        exported = Set{String}()
        for m in eachmatch(r"^export (.+)$"m, code)
            union!(exported, strip.(split(m.captures[1], ",")))
        end
        @test "ManagedListener" in exported && !any(startswith("_rb_"), exported)
        @test !any(n -> endswith(n, "_base") || endswith(n, "_base_ptr"), exported) && occursin("\nfunction vo_Listener_onText_base(", code)
        @test !haskey(over, "brought")
    end

    @testset "called by the library" begin
        r = run_isolated(`-t4 $(joinpath(VOL_DIR, "probe.jl")) $wrapper`; timeout = 600)
        verdicts = probe_verdicts(r.output)
        @test r.ok && haskey(verdicts, "PROBE_DONE")
        delete!(verdicts, "PROBE_DONE")
        for name in sort!(collect(keys(verdicts)))
            @test (name, verdicts[name]) == (name, "PASS")
        end
        @test length(verdicts) == count("\nprobe(\"", read(joinpath(VOL_DIR, "probe.jl"), String)) > 25
    end
end
end # requires
