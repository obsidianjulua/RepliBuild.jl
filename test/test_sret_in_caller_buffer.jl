# =============================================================================
# A pass-by-reference return is built in the caller's buffer, live (2026-11-13)
#
# A record that is non-trivial for the purposes of calls (DW_CC_pass_by_reference)
# comes back through a hidden pointer, and C++ constructs it there. The Tier 2
# thunk used to pass its own alloca as that pointer and return the bytes, which
# MLIR's C-interface wrapper copied into the caller's buffer: a bytewise move,
# which C++ forbids for such an object. It held only for records with no pointer
# into themselves; libstdc++'s short std::string came back pointing at the
# thunk's dead frame. Now the thunk forwards the caller's buffer from argument
# slot 0 (`FunctionGen.returns_in_caller_buffer`, `thunk_symbol`).
#
# sret_inplace_test's SelfRef stores its own address; returned by value, that
# address must be the buffer the caller passed. Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const SRET_DIR = joinpath(@__DIR__, "sret_inplace_test")

# The same library a second time, optimized and under `-Xclang
# -fno-use-ctor-homing` (2026-12-12), where its DWARF only declares
# `std::basic_string<char>` (the C++ runtime declares the instantiation
# `extern`): the build reads the string's layout, constructor and destructor
# from a unit of the toolchain (`Compiler._describe_declared_strings!`), and
# every assertion below holds the same. Without that the second build has no
# `string_layout`: no string parameter takes a Julia string and no string
# return is a `String`.
const SRET_FLAG_SETS = (("constructor homing", ["-std=c++17", "-fPIC"]),
                        ("no constructor homing", ["-std=c++17", "-fPIC", "-O2", "-Xclang", "-fno-use-ctor-homing"]))

if requires("A pass-by-reference return is built in the caller's buffer", :libJLCS, :clangxx)
@testset "A pass-by-reference return is built in the caller's buffer" begin
for (flag_label, flag_set) in SRET_FLAG_SETS
@testset "$flag_label" begin
    toml_path = joinpath(SRET_DIR, "replibuild.toml")
    # Regenerated each run: it holds absolute, machine-local paths.
    write(toml_path, """
    [project]
    name = "sret_inplace"
    root = "$(escape_string(SRET_DIR))"

    [compile]
    flags = [$(join(repr.(flag_set), ", "))]
    source_files = ["$(escape_string(joinpath(SRET_DIR, "src", "sret.cpp")))"]
    include_dirs = ["$(escape_string(joinpath(SRET_DIR, "include")))"]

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
    md = RepliBuild._read_json(joinpath(dirname(wrapper), "compilation_metadata.json"))
    @test get(get(md["record_abi"], "SelfRef", Dict()), "pass", nothing) == "reference"
    # What the library's own DWARF says of `std::basic_string<char>`: only
    # declared without constructor homing, so that build is the other shape.
    declared = [k for (k, v) in RepliBuild.Compiler.extract_dwarf_return_types(String(md["binary_path"]))[5]
                if v isa AbstractDict && get(v, "declaration_only", false) == true]
    flag_label == "no constructor homing" &&
        @test any(startswith("basic_string<char,"), declared)
    # The build recorded the constructor a parameter is built with (2026-11-15):
    # the DWARF's unified `C4` key from a `const char*`, which libc++ ABI-tags
    # (`C4B9nqe230104EPKc…`, every member it keeps out of its ABI) and
    # libstdc++ does not (`C4EPKc…`).
    skey = findfirst(startswith("basic_string<char"), collect(keys(md["record_abi"])))
    @test skey !== nothing
    if skey !== nothing
        skey = collect(keys(md["record_abi"]))[skey]
        lay = get(md["record_abi"][skey], "string_layout", Dict())
        ctor = String(something(get(lay, "constructor", nothing), ""))
        @test occursin(r"C4(?:B[0-9]+[A-Za-z0-9_]+?)*EPKc", ctor)
        # ...and whether a wrapper can find it (2026-12-01): libstdc++ exports
        # its constructor; libc++ exports none, and the build then compiled a
        # function that builds the string into the library.
        bound = get(lay, "constructor_bound", nothing)
        @test bound isa Bool
        code = read(wrapper, String)
        @test occursin("function str_size(s::$(RepliBuild.Wrapper._STD_STRING_PARAM))", code)
        @test occursin("function str_size_v(s::$(RepliBuild.Wrapper._STD_STRING_PARAM))", code)
        @test occursin("function kind_of(s::$(RepliBuild.Wrapper._STD_STRING_PARAM))", code)
        # The call that builds the argument, exactly, for the answer this host's
        # build recorded: its size and the complete-object destructor from the
        # DWARF, and the constructor's `C1` symbol or the build's function.
        bytes = Int(RepliBuild.JLCSIRGenerator.FunctionGen._parse_num(md["record_abi"][skey]["byte_size"]))
        d1 = replace(String(lay["destructor"]), r"D[24]Ev$" => "D1Ev")
        if bound === true
            c1 = replace(ctor, r"C4(?=(?:B[0-9]+[A-Za-z0-9_]+?)*E)" => "C1"; count = 1)
            @test occursin("RepliBuild.StdStrings.string_arg(s, $bytes, LIBRARY_PATH, \"$c1\", " *
                           "$(lay["constructor_allocator"]), \"$d1\", \"str_size\")", code)
        elseif bound === false
            own = get(get(md, "ownership", Dict()), "types", Dict())
            builder = String(something(get(get(own, skey, Dict()), "string_symbol", nothing), ""))
            @test occursin(r"^replibuild_own_string_\d+$", builder)
            # ...exported by the library the wrapper loads.
            @test builder in something(RepliBuild.Compiler._runtime_defined_names(String(md["binary_path"])), Set{String}())
            @test occursin("RepliBuild.StdStrings.string_arg(s, $bytes, LIBRARY_PATH, " *
                           "RepliBuild.StdStrings.Builder(\"$builder\"), \"$d1\", \"str_size\")", code)
        end
        @test occursin("finally RepliBuild.StdStrings.release!(_rb_s1) end", code)
    end

    r = run_isolated(`$(joinpath(SRET_DIR, "probe_sret.jl")) $wrapper`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    names = ["built_in_the_callers_buffer", "stl_string_built_in_the_callers_buffer",
             "std_string_is_a_julia_string", "wstring_is_held_not_decoded",
             "wrapper_call_site", "stale_call_says_rewrap",
             "std_string_parameter_from_julia_string", "std_string_overload_beside_const_char",
             "std_string_parameter_pointer_passthrough", "std_string_parameter_ended_on_throw",
             "std_string_parameter_no_leak", "std_string_refusals_stay",
             "trivial_record_unchanged"]
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
    @test count(n -> haskey(v, n), names) == length(names)
end
end
end
end # requires
