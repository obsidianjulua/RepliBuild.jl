# =============================================================================
# Inline member functions whose symbols carry an ABI tag, live (2026-12-12)
#
# test_abi_tagged_inline_methods.jl (unit) checks the spelling, the plans and
# the readings of the unit's IR. This builds test/abi_tag_inline_test (inline
# getters returning `std::string` by value and by `const&`, a tagged member
# with a default argument, a tagged static one, a tagged operator, an explicit
# `abi_tag` on a member and on a class, and an untagged control), wraps it,
# and calls each member from a child against the library's own readers.
# Before the fix every tagged member was skipped as "cannot be named in C++".
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())
ENV["REPLIBUILD_JULIA_ENV"] = "none"

const ABI_TAG_DIR = joinpath(@__DIR__, "abi_tag_inline_test")

if requires("ABI-tagged inline member functions, live", :libJLCS, :clangxx)
@testset "ABI-tagged inline member functions, live" begin
    toml_path = joinpath(ABI_TAG_DIR, "replibuild.toml")
    src = joinpath(ABI_TAG_DIR, "src", "abi_tag.cpp")
    inc = joinpath(ABI_TAG_DIR, "include")

    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "abitaginline"
    # escape_string on every interpolated path: TOML basic strings take escapes.
    root = "$(escape_string(ABI_TAG_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
    source_files = ["$(escape_string(src))"]
    include_dirs = ["$(escape_string(inc))"]

    [link]
    enable_lto = false
    optimization_level = "2"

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
    RepliBuild.wrap(toml_path)
    wrapper = joinpath(ABI_TAG_DIR, "julia", "Abitaginline.jl")
    @test isfile(wrapper)
    code = read(wrapper, String)
    md = RepliBuild._read_json(joinpath(ABI_TAG_DIR, "julia", "compilation_metadata.json"))
    mangled = Set(String(f["mangled"]) for f in md["functions"])

    # libstdc++'s `std::string` is `std::__cxx11::basic_string`, tagged
    # `cxx11`; libc++'s carries no tag, and its members have none to test.
    libstdcxx = "_ZNK2at5Label4textB5cxx11Ev" in mangled ||
                any(f -> occursin("__cxx11", String(get(f, "demangled", ""))), md["functions"])

    @testset "the forced unit defined every member, tagged or not" begin
        forced = Set(String(f["symbol"]) for f in md["inline_methods"]["forced"] if f["emitted"] == true)
        want = libstdcxx ?
            ["_ZN2at5Label6repeatB5cxx11Eci", "_ZNK2at5Label3padB5cxx11Eic", "_ZNK2at5Label4textB5cxx11Ev",
             "_ZNK2at5Label5upperB5cxx11Ev", "_ZNK2at5LabelclB5cxx11Ei", "_ZNK2at6TaggedB2t14noteB5cxx11Ev"] :
            String[]
        # The explicit tags and the control, on every C++ runtime.
        append!(want, ["_ZNK2at5Label6lengthEv", "_ZNK2at5Label7versionB2v2Ev",
                       "_ZNK2at6TaggedB2t13addEi", "_ZNK2at6TaggedB2t13getEv"])
        for s in want
            @test (s, s in forced, s in mangled) == (s, true, true)
        end
        @test isempty(md["inline_methods"]["skipped"])
        # The tagged class's constructor too.
        @test "_ZN2at6TaggedB2t1C4Ei" in Set(String(f["symbol"]) for f in md["inline_constructors"]["forced"])
        # The unit spells each member as source does: no tag in the C++.
        unit = read(joinpath(ABI_TAG_DIR, ".replibuild_cache", "replibuild_ctors.cpp"), String)
        @test !occursin("[abi:", unit)
        @test occursin("replibuild_force::args<>::mc(&at::Label::text);", unit)
        @test occursin("replibuild_force::args<char, int>::m(&at::Label::repeat);", unit)
        @test occursin("replibuild_force::args<>::mc(&at::Tagged::get);", unit)
    end

    @testset "the short calls of tagged members keep the member's name" begin
        bound = Dict(String(r["symbol"]) => r for r in md["default_arguments"]["bound"])
        if libstdcxx
            @test bound["_ZNK2at5Label3padB5cxx11Eic"]["demangled"] == "at::Label::pad[abi:cxx11](int) const"
            # The static member's call on no object, whose function is tagged
            # (`s<id>B5cxx11E`): read by `_forced_row_function`.
            r = bound["_ZN2at5Label6repeatB5cxx11Eci"]
            @test get(r, "static", false) == true
            @test r["demangled"] == "at::Label::repeat[abi:cxx11](char)"
            @test occursin("B5cxx11E", String(r["shim"]))
        end
        @test bound["_ZNK2at6TaggedB2t13addEi"]["demangled"] == "at::Tagged[abi:t1]::add() const"
        # The tagged class is made with `new` and deleted by the build's `del`.
        @test haskey(md["heap_constructors"]["deleters"], "Tagged")
        @test occursin("\nManagedTagged(args...) = ManagedTagged(_rb_new_Tagged(args...))", code)
    end

    @testset "the wrapper binds each under its symbol's name" begin
        for n in ["at_Label_length", "at_Label_version_abi_v2", "at_Tagged_abi_t1_get", "at_Tagged_abi_t1_add"]
            @test (n, occursin("\nfunction $n(", code)) == (n, true)
        end
        if libstdcxx
            for n in ["at_Label_text_abi_cxx11", "at_Label_upper_abi_cxx11", "at_Label_pad_abi_cxx11",
                      "at_Label_repeat_abi_cxx11", "at_Label_operatorcall", "at_Tagged_abi_t1_note_abi_cxx11"]
                @test (n, occursin("\nfunction $n(", code)) == (n, true)
            end
            # Two methods each: the member and its short call.
            @test count("\nfunction at_Label_pad_abi_cxx11(", code) == 2
            @test count("\nfunction at_Label_repeat_abi_cxx11(", code) == 2
        end
    end

    if libstdcxx
        @testset "called through the wrapper, from a child, against the library's readers" begin
            r = run_isolated(`$(joinpath(ABI_TAG_DIR, "probe_abi_tag.jl")) $wrapper`)
            v = probe_verdicts(r.output)
            @test r.ok
            @test haskey(v, "PROBE_DONE")
            names = ["library_reader", "tagged_by_reference_and_value", "tagged_default_argument",
                     "tagged_static_default_argument", "tagged_operator", "explicit_tag_and_control",
                     "tagged_class"]
            for n in names
                @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
            end
            @test count(n -> haskey(v, n), names) == length(names)
        end
    else
        @info "ABI-tagged inline members: the C++ runtime's std::string carries no tag; the probe's string cases are libstdc++'s"
    end
end
end # requires
