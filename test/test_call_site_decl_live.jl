# =============================================================================
# A member another unit only calls keeps its access, live (2026-12-31)
#
# test_call_site_decl.jl (unit) checks the readings on text. This builds
# test/call_site_decl_test at -O2 with the calling unit first and then last,
# wraps the first, and makes the calls from a child: `match(subject)` had no
# wrapper, and an untyped object pointer went to the static
# `match(subject, pattern)`, which read the object as a std::string.
# Needs clang++ and libJLCS.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const CALL_SITE_DIR = joinpath(@__DIR__, "call_site_decl_test")

if requires("a member declared for a call, live", :libJLCS, :clangxx)
@testset "a member declared for a call, live" begin
    toml_path = joinpath(CALL_SITE_DIR, "replibuild.toml")
    src(n) = escape_string(joinpath(CALL_SITE_DIR, "src", n))
    # Regenerated each run: it holds absolute, machine-local paths.
    config(order) = """
    [project]
    name = "callsite"
    root = "$(escape_string(CALL_SITE_DIR))"

    [compile]
    flags = ["-std=c++17", "-fPIC", "-O2"]
    source_files = [$(join(("\"$(src(n))\"" for n in order), ", "))]
    include_dirs = ["$(escape_string(joinpath(CALL_SITE_DIR, "include")))"]

    [link]
    optimization_level = "2"

    [binary]
    type = "shared"

    [wrap]
    language = "cpp"

    [cache]
    enabled = false
    """
    STR = "ERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE"
    want = Dict("_ZNK2cs2RE5match$(STR)m" => "public", "_ZNK2cs2RE4find$(STR)m" => "public",
                "_ZNK2cs2RE7guarded$(STR)m" => "protected", "_ZNK2cs2RE6secret$(STR)m" => "private",
                "_ZNK2cs3Box5shownEii" => "public", "_ZNK2cs3Box6hiddenEii" => "private")
    called = ["_ZNK2cs2RE5match$(STR)m", "_ZNK2cs2RE7guarded$(STR)m", "_ZNK2cs2RE6secret$(STR)m",
              "_ZNK2cs3Box5shownEii", "_ZNK2cs3Box6hiddenEii"]
    clang_major = parse(Int, match(r"version (\d+)", read(`clang++ --version`, String)).captures[1])
    lost_somewhere = false
    for order in (["re.cpp", "user.cpp", "gate.cpp"], ["user.cpp", "re.cpp", "gate.cpp"])   # the last one is wrapped
        write(toml_path, config(order))
        redirect_stdout(() -> RepliBuild.build(toml_path), devnull)
        out = built_output(toml_path)            # a rebuild's set, before `wrap` publishes it
        md = RepliBuild._read_json(joinpath(out, "compilation_metadata.json"))
        rows = Dict(String(r["symbol"]) => String(r["accessibility"])
                    for c in ("RE", "Box") for r in md["record_abi"][c]["methods"])
        @testset "access, $(first(order)) first" begin
            for s in sort!(collect(keys(want)))
                @test (s, get(rows, s, "no row")) == (s, want[s])
            end
        end
        @testset "the unit's calls, $(first(order)) first" begin
            # (member, arguments left out), the protected and private ones absent.
            got = sort!([String(r["of"]) for r in (get(f, "default_arguments", nothing) for f in md["functions"])
                         if r isa AbstractDict])
            for (s, access) in want
                @test (s, s in got) == (s, access == "public")
            end
        end
        @testset "a member no unit states the access of, $(first(order)) first" begin
            gate = Dict(String(r["symbol"]) => r for r in md["record_abi"]["Gate"]["methods"])
            # Never taken for public, but asked about: the compiler keeps
            # the public one's call and drops the private one's.
            asked = get(gate["_ZNK2cs4Gate4sizeEii"], "access_unstated", false)
            @test asked == get(gate["_ZNK2cs4Gate5innerEii"], "access_unstated", false)
            @test gate["_ZNK2cs4Gate4sizeEii"]["accessibility"] == (asked ? "private" : "public")
            @test gate["_ZNK2cs4Gate5innerEii"]["accessibility"] == "private"
            of = [String(f["default_arguments"]["of"]) for f in md["functions"] if haskey(f, "default_arguments")]
            @test "_ZNK2cs4Gate4sizeEii" in of
            @test !("_ZNK2cs4Gate5innerEii" in of)
            clang_major == 23 && @test asked
        end
        # Whether this library's DWARF, read alone, lost the member's access.
        lib = joinpath(out, "libcallsite.so")
        (_, _, _, _, abi) = RepliBuild.Compiler.extract_dwarf_return_types(lib)
        dwarf = Dict(String(r["symbol"]) => String(r["accessibility"]) for r in abi["RE"]["methods"])
        lost_somewhere |= dwarf[called[1]] == "private"
        # Both DWARF readers give one answer about it.
        other = withenv(() -> RepliBuild.Compiler.extract_dwarf_return_types(lib)[5], "REPLIBUILD_DWARF" => "libdw")
        @test other["RE"]["methods"] == abi["RE"]["methods"]
        @test other["Box"]["methods"] == abi["Box"]["methods"]
    end
    # The shape itself, or this test shows nothing. Whether the calling unit
    # gets such a declaration is the compiler's choice: clang 23 makes one,
    # Julia's clang 18 and 20 did not for the same source. Where it is made,
    # one of the two orders loses the access.
    made = mktempdir() do dir
        ll = joinpath(dir, "user.ll")
        run(`clang++ -std=c++17 -fPIC -O2 -g -S -emit-llvm -I$(joinpath(CALL_SITE_DIR, "include")) $(joinpath(CALL_SITE_DIR, "src", "user.cpp")) -o $ll`)
        RepliBuild.Compiler._member_declarations([ll])
    end
    unstated = get(made, called[1], :none) === :unstated
    @test lost_somewhere == unstated
    clang_major == 23 && @test unstated

    RepliBuild.wrap(toml_path)
    r = run_isolated(`$(joinpath(CALL_SITE_DIR, "probe_call_site_decl.jl")) $(joinpath(CALL_SITE_DIR, "julia", "Callsite.jl"))`)
    v = probe_verdicts(r.output)
    @test r.ok
    @test haskey(v, "PROBE_DONE")
    names = ["whole_call", "short_call_untyped", "short_call_untyped_no_match", "short_call_typed",
             "not_called_inline", "static_on_no_object", "static_no_match", "short_call_owned",
             "struct_short_call", "private_no_short_call", "protected_no_short_call",
             "struct_private_no_short_call",
             "unstated_whole_call", "unstated_short_call", "unstated_private_no_short_call"]
    for n in names
        @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
    end
end
end # requires
