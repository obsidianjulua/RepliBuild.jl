# =============================================================================
# Templates constrained with enable_if are named by their demangling, live
# (2026-12-12)
#
# clang 17 and later mangle a defaulted non-type template parameter of
# dependent type (`typename std::enable_if<…, int>::type = 0`) with the
# Itanium `Tn` prefix. GNU nm and the libstdc++ Julia loads cannot read it,
# so such a function reached the metadata with its symbol as its demangled
# name, and the wrapper named it by the symbol, last `_` dropped. The build
# now hands a name they refuse to the LLVM demangler (`Compiler._demangle`,
# test_demangle_fallback.jl). This builds test/tn_template_test, whose
# [types] instantiate names a member function template of a class template,
# one taking a parameter, and two free function templates (C++11 and C++17
# spellings), checks each symbol carries `Tn`, has its demangling and its
# derived name, and calls them under those names in a child.
# Needs clang++, libJLCS and an llvm-cxxfilt (the system's or the bundled).
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const TN_DIR = joinpath(@__DIR__, "tn_template_test")

# Entry => (what the demangling must be, the Julia name it derives).
const TN_ENTRIES = [
    "tnt::Box<double>::twice<double>"  => ("double tnt::Box<double>::twice<double, 0>() const", "tnt_Box_double_twice_double_0"),
    "tnt::Box<double>::scaled<double>" => ("double tnt::Box<double>::scaled<double, 0>(double) const", "tnt_Box_double_scaled_double_0"),
    "tnt::half_of<double>"             => ("double tnt::half_of<double, 0>(double)", "tnt_half_of_double_0"),
    "tnt::doubled<int>"                => ("int tnt::doubled<int, 0>(int)", "tnt_doubled_int_0"),
]

if requires("templates constrained with enable_if, live", :libJLCS, :clangxx, :llvm_cxxfilt)
@testset "templates constrained with enable_if, live" begin
    toml_path = joinpath(TN_DIR, "replibuild.toml")
    md_path() = joinpath(built_output(toml_path), "compilation_metadata.json")
    wrapper = joinpath(TN_DIR, "julia", "TnTemplate.jl")
    # Regenerated per build: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "tn_template"
    root = "$(escape_string(TN_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2", "-fstandalone-debug"]
    source_files = ["$(escape_string(joinpath(TN_DIR, "src", "tnt.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(TN_DIR, "include")))"]

    [link]
    enable_lto = false
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [types]
    template_headers = ["tnt/tnt.hpp"]
    instantiate = [$(join(repr.(first.(TN_ENTRIES)), ", "))]

    [cache]
    enabled = false
    """)
    redirect_stdout(devnull) do
        RepliBuild.build(toml_path)
    end
    md = RepliBuild._read_json(md_path())
    tn_rows = [f for f in md["functions"] if occursin("Tn", String(f["mangled"]))]
    # Every listed instance is a `Tn` symbol on this compiler, or the test
    # proves nothing.
    @test length(tn_rows) == length(TN_ENTRIES)
    have = Set(String(f["demangled"]) for f in tn_rows)
    for (entry, (text, _)) in TN_ENTRIES
        @test (entry, text in have) == (entry, true)
    end
    # No row is left with its symbol for a demangling.
    @test !any(f -> String(f["demangled"]) == String(f["mangled"]) && startswith(String(f["mangled"]), "_Z"),
               md["functions"])

    RepliBuild.wrap(toml_path)
    text = read(wrapper, String)
    for (entry, (demangled, jname)) in TN_ENTRIES
        @test (entry, occursin("function $(jname)(", text)) == (entry, true)
        @test (entry, occursin("Wrapper for `$(demangled)`", text)) == (entry, true)
    end
    # No function is named by a symbol.
    @test !occursin(r"^function _Z"m, text)

    r = run_isolated(`$(joinpath(TN_DIR, "probe_tn.jl")) $wrapper`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    names = ["library_function", "member_template_of_class_template", "free_function_template",
             "free_function_template_cxx17"]
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test count(n -> haskey(v, n), names) == length(names)
end
end # requires
