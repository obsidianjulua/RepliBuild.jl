# =============================================================================
# `[types] records` for a C library, live (2026-12-31)
#
# A type only the public header mentions is in no unit's debug information, so
# the wrapper had none (libuv's `union uv_any_handle`), and a C recipe's key was
# ignored. Builds test/c_records_test without the key, with it, and with entries
# that cannot work: the module gains exactly the types named, one per way C
# spells a type and one of a system header; each is the storage the library
# fills, in a child; its size is the compiler's. test_visible_records.jl (unit)
# has the unit's text and the refusals.
# Needs the C bucket's clang alone.
# =============================================================================

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const C_RECORDS_DIR = joinpath(@__DIR__, "c_records_test")

@testset "[types] records of a C library, live" begin
    get!(ENV, "REPLIBUILD_HOME", mktempdir())
    work = mktempdir()
    cp(joinpath(C_RECORDS_DIR, "crec.c"), joinpath(work, "crec.c"))
    cp(joinpath(C_RECORDS_DIR, "crec.h"), joinpath(work, "crec.h"))
    toml = joinpath(work, "replibuild.toml")
    write_toml(types; wrap = "") = write(toml, """
        [project]
        name = "crec"
        root = "."

        [compile]
        flags = ["-O2", "-fPIC"]
        include_dirs = ["."]
        source_files = ["crec.c"]

        [binary]
        type = "shared"

        [wrap]
        language = "c"
        shim_headers = ["crec.h"]
        $wrap

        $types
        """)
    function quietly(f)
        mktemp() do path, io
            redirect_stdout(f, io)
            close(io)
            read(path, String)
        end
    end
    wrapper = joinpath(work, "julia", "Crec.jl")
    metadata() = RepliBuild._read_json(joinpath(built_output(toml), "compilation_metadata.json"))
    unit = joinpath(work, ".replibuild_cache", "replibuild_records.c")
    # The names a module binds at top level, read off its text.
    bound() = Set{String}(m.captures[1] for m in eachmatch(
        r"^(?:const|(?:mutable )?struct|primitive type|function)\s+([A-Za-z_]\w*)"m, read(wrapper, String)))

    write_toml("")
    quietly(() -> (RepliBuild.build(toml); RepliBuild.wrap(toml)))
    without = bound()
    functions = length(metadata()["functions"])
    @test !isfile(unit) && !("any_req" in without) && "req_fill" in without

    entries = ["any_req_t", "slots_t", "enum crec_mode", "crec_port", "struct sockaddr_storage"]
    asked = """
        [types]
        template_headers = ["<sys/socket.h>"]
        records = $(repr(entries))
        """
    write_toml(asked)
    said = ""
    (logs, _) = Test.collect_test_logs() do
        said = quietly(() -> (RepliBuild.build(toml); RepliBuild.wrap(toml)))
    end

    @testset "the module gains exactly the types named" begin
        @test !any(l -> occursin("records", string(l.message)), logs)
        @test occursin("types: declared in a system header: struct sockaddr_storage", said)
        # The enum was there before, read from the header; the debug information
        # describes it now. A union's accessors come with it.
        gained = filter(n -> !occursin(r"^([gs]et_any_req_|STRUCT_|Base$)", n), setdiff(bound(), without))
        @test sort!(collect(gained)) == ["any_req", "any_req_t", "crec_port", "slots_t", "sockaddr_storage"]
        md = metadata()
        @test haskey(md["struct_definitions"], "__enum__crec_mode") && "crec_mode" in bound()
        @test !haskey(md["struct_definitions"], "not_asked")
        @test length(md["functions"]) == functions
        @test !any(contains("replibuild_record"), keys(md["globals"]))
        @test !occursin("replibuild_record", read(wrapper, String))
        # Built by the C bucket's compiler, as the library's own source is.
        ir = filter(f -> startswith(f, "replibuild_records.c") && endswith(f, ".ll"), readdir(joinpath(work, "build")))
        @test length(ir) == 1
        producer(f) = match(r"producer: \"([^\"]*)\"", read(joinpath(work, "build", f), String)).captures[1]
        own = filter(f -> startswith(f, "crec.c") && endswith(f, ".ll"), readdir(joinpath(work, "build")))
        @test producer(only(ir)) == producer(only(own))
    end

    @testset "each is storage the library fills" begin
        r = run_isolated(`$(joinpath(C_RECORDS_DIR, "probe.jl")) $wrapper`)
        v = probe_verdicts(r.output)
        @test r.ok && haskey(v, "PROBE_DONE")
        names = ["union_storage", "typedef_name", "struct_without_tag", "enum", "system_struct"]
        for n in names
            @test (n, get(v, n, "no PROBE line")) == (n, "PASS")
        end
    end

    @testset "sizes and offsets are the compiler's" begin
        defs = metadata()["struct_definitions"]
        size_of(k) = (s = defs[k]["byte_size"]; s isa Integer ? Int(s) :
                      startswith(s, "0x") ? parse(Int, s[3:end]; base = 16) : parse(Int, s))
        check = joinpath(work, "check.c")
        write(check, """
            #include "crec.h"
            #include <sys/socket.h>
            _Static_assert(sizeof(union any_req) == $(size_of("any_req")), "union");
            _Static_assert(sizeof(slots_t) == $(size_of("slots_t")), "slots");
            _Static_assert(sizeof(struct sockaddr_storage) == $(size_of("sockaddr_storage")), "system");
            """)
        @test success(`$(RepliBuild.Compiler._probe_compiler(:c)) -fsyntax-only -I$work $check`)
    end

    @testset "surface_types_only keeps what the recipe names, and what that holds" begin
        write_toml(asked; wrap = "surface_types_only = true")
        quietly(() -> (RepliBuild.build(toml); RepliBuild.wrap(toml)))
        @test issubset(["any_req", "a_req", "b_req", "slots_t", "crec_mode", "sockaddr_storage"], bound())
    end

    @testset "an entry that does not compile is a build error naming it" begin
        write_toml("[types]\nrecords = [\"any_req_t\", \"union any_rek\", \"struct never_defined\", \"slot_t\"]\n")
        err = ""
        quietly(() -> (err = try RepliBuild.build(toml); "" catch e; sprint(showerror, e) end))
        @test occursin("[types] records: 3 entries do not compile", err) && occursin("(crec.h)", err)
        @test occursin("union any_rek:", err) && occursin("struct never_defined:", err) &&
              occursin("incomplete type", err) && occursin("slot_t:", err)
        @test !occursin("any_req_t:", err)
    end

    @testset "one that compiles and has no definition is a warning naming it" begin
        write_toml("[types]\ntemplate_headers = [\"<stdlib.h>\"]\nrecords = [\"any_req_t\", \"int\", \"div_t\"]\n")
        @test_logs (:warn, r"\[types\] records: 2 type\(s\).*: int, div_t\."s) match_mode = :any begin
            quietly(() -> RepliBuild.build(toml))
        end
    end
end
