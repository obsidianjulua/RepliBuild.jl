#!/usr/bin/env julia
# RepliBuild.jl — the pkg suite: what `Pkg.test()` and registration need.
#
# The package loads, VERSION has one source, the config surface, the environment
# doctor, and the structural guards over the test tree (test/suites.jl: every
# test file in exactly one suite, no include-time exit, every import declared).
# Seconds, no C/C++ toolchain.
#
# The toolchain-free regression tests are the unit suite,
#     julia --project=. test/unit.jl            (test/run.jl unit)
# and everything that compiles, links or JITs is the dev suite,
#     julia --project=. test/devtests.jl        (test/run.jl dev)
# both selectable by area or by diff: test/run.jl --help.

using Test
using RepliBuild

# The registry and the Julia environments are the user's. `register` writes to
# ~/.replibuild and adds packages to the default Julia environment, so the suite
# points both somewhere else first; a test that wants either names it.
ENV["REPLIBUILD_HOME"] = mktempdir()
ENV["REPLIBUILD_JULIA_ENV"] = "none"

@testset "RepliBuild.jl" begin

    @testset "Package loads" begin
        # VERSION const must track Project.toml — the pre-3.0.0 three-way
        # version drift started exactly here (hardcoded literals go stale)
        @test RepliBuild.VERSION == pkgversion(RepliBuild)
        @test isdefined(RepliBuild, :discover)
        @test isdefined(RepliBuild, :build)
        @test isdefined(RepliBuild, :wrap)
        @test isdefined(RepliBuild, :clean)
        @test isdefined(RepliBuild, :info)
        @test isdefined(RepliBuild, :check_environment)
        @test isdefined(RepliBuild, :search)
    end

    @testset "ConfigurationManager" begin
        cfg = RepliBuild.ConfigurationManager

        mktempdir() do dir
            toml_path = joinpath(dir, "replibuild.toml")
            write(toml_path, """
            [project]
            name = "test_pkg"
            uuid = "00000000-0000-0000-0000-000000000000"
            root = "."

            [compile]
            source_files = ["src/foo.cpp"]
            include_dirs = ["include"]
            flags = ["-std=c++17"]

            [link]
            enable_lto = false
            optimization_level = "2"

            [binary]
            type = "shared"

            [wrap]
            style = "module"
            """)

            config = cfg.load_config(toml_path)
            @test config.project.name == "test_pkg"
            @test "-std=c++17" in config.compile.flags
            @test config.link.optimization_level == "2"
            @test config.binary.type == :shared
        end
    end

    @testset "DWARFParser types" begin
        dp = RepliBuild.DWARFParser

        vm = dp.VirtualMethod("foo", "_ZN1A3fooEv", 0, "int", String[])
        @test vm.name == "foo"
        @test vm.slot == 0

        ci = dp.ClassInfo("A", 0, String[], [vm], dp.MemberInfo[], 8)
        @test ci.name == "A"
        @test length(ci.virtual_methods) == 1
    end

    @testset "JLCSIRGenerator" begin
        dp = RepliBuild.DWARFParser
        gen = RepliBuild.JLCSIRGenerator

        vm = dp.VirtualMethod("bar", "_ZN1B3barEv", 0, "void", ["int"])
        ci = dp.ClassInfo("B", 0, String[], [vm], dp.MemberInfo[], 8)

        ir = gen.generate_type_info_ir("B", ci, UInt64(0x1000))
        @test contains(ir, "jlcs.type_info")
        @test contains(ir, "\"B\"")

        ir_m = gen.generate_virtual_method_ir(vm, UInt64(0x2000))
        @test contains(ir_m, "thunk__ZN1B3barEv")
    end

    @testset "MLIR native library" begin
        mlir = RepliBuild.MLIRNative
        if isfile(mlir.libJLCS_path(; install = false))
            ctx = mlir.create_context()
            @test ctx != C_NULL

            mod = mlir.parse_module(ctx, """
                module { func.func @id(%x: i32) -> i32 { return %x : i32 } }
            """)
            @test mod != C_NULL

            mlir.destroy_context(ctx)
        else
            @info "libJLCS not found — skipping MLIR native tests (Tier 1 still works)"
        end
    end

    @testset "Environment doctor" begin
        status = RepliBuild.check_environment(verbose=false)
        @test hasproperty(status, :ready) || hasfield(typeof(status), :ready)
    end
end

# ── Version is one number, read two ways (no toolchain) ──────────────────────
# `RepliBuild.VERSION` is derived from Project.toml, so this is not tautological:
# `pkgversion` answers from Julia's own package resolution, an independent path.
# Agreement means the file the module read and the file Julia loaded are the same
# one — which is exactly what breaks when a package is dev'd from one checkout
# and loaded from another.
#
# It matters because VERSION feeds `_generator_fingerprint`, which gates the
# registry build cache: a wrong version there serves a stale-codegen wrapper
# instead of rebuilding it.

@testset "Version has a single source of truth" begin
    # Explicit: runtests.jl loads only Test + RepliBuild, and a name that happens
    # to resolve through a dependency today is one refactor from an
    # `UndefVarError` that a try/catch would swallow into a vacuous pass.
    import TOML

    declared = VersionNumber(TOML.parsefile(joinpath(@__DIR__, "..", "Project.toml"))["version"])
    @test RepliBuild.VERSION == declared
    @test RepliBuild.VERSION == pkgversion(RepliBuild)

    # A hardcoded literal would satisfy the checks above on the day it was
    # written and drift the next time Project.toml moved. Assert the derivation
    # itself, so re-introducing a literal fails here rather than silently later.
    src = read(joinpath(@__DIR__, "..", "src", "RepliBuild.jl"), String)
    @test occursin("VersionNumber(TOML.parsefile(_PROJECT_TOML)", src)
    @test occursin("include_dependency(_PROJECT_TOML)", src)
    @test !occursin(r"const VERSION = v\"", src)
end

# ── Suite wiring guard (no toolchain required) ───────────────────────────────
# A test file that no suite includes is a test that silently never runs. That
# is exactly what happened to test_tier1_dispatch.jl: it shipped with the M3
# slicing commit wired into neither suite and went unnoticed until an audit
# ran it by hand (2026-07-25, 42/42 on first execution). Nothing structural
# prevented it, so: every test_*.jl in test/ must be listed in test/suites.jl,
# in exactly one suite, or named in its EXPERIMENTAL list. The suites do not
# `include` test files themselves any more (run.jl reads the list), so a stray
# include in a suite file is a second owner and fails here too.

include(joinpath(@__DIR__, "suites.jl"))

# test/run.jl, loaded for its functions (the selection tests below): into a
# module of its own, with RUN_JL_AS_LIBRARY set so that its entry point stays
# out of it even when this file runs as one of the runner's own jobs.
const RUNNER = let m = Module(:RunJL)
    Core.eval(m, :(const RUN_JL_AS_LIBRARY = true))
    # A new module has its own `include` from Julia 1.14 on, and none before.
    isdefined(m, :include) || Core.eval(m, :(include(path) = Base.include($m, path)))
    Base.include(m, joinpath(@__DIR__, "run.jl"))
    m
end

@testset "Every test file is wired into exactly one suite" begin
    test_files = sort!(filter(f -> startswith(f, "test_") && endswith(f, ".jl"), readdir(@__DIR__)))
    @test length(test_files) > 10        # readdir sanity — the scan found the suite

    listed = [basename(t.file) for t in TESTS]
    # Listed twice is two owners.
    dup = [f for f in unique(listed) if count(==(f), listed) > 1]
    @test isempty(dup)
    # Listed but gone is a claim about nothing; the full relative path must exist.
    missing_listed = [t.file for t in TESTS if !isfile(joinpath(@__DIR__, t.file))]
    @test isempty(missing_listed)

    # DELIBERATELY UNWIRED — Tier 1 (llvmcall + bitcode slicing) is quarantined
    # (CLAUDE.md). This list is the difference between "quarantined" and
    # "silently rotted": a new file still fails below until someone lists it,
    # and the two asserts keep the list itself from going stale.
    missing_exempt = filter(f -> !(f in test_files), EXPERIMENTAL)
    @test isempty(missing_exempt)
    leaked = filter(f -> f in listed, EXPERIMENTAL)
    @test isempty(leaked)

    unwired = filter(f -> !(f in listed) && !(f in EXPERIMENTAL), test_files)
    isempty(unwired) || @warn "Test files in no suite — they never run; list them in test/suites.jl" unwired
    @test isempty(unwired)

    # Every suite has a body, and the areas, locks and `after` edges name things
    # that exist: a fixture lock is a directory under test/, an `after` job is a
    # fixture or a listed file, an area is one `areas_of_path` can answer.
    @test count(t -> t.suite === :unit, TESTS) > 5
    @test count(t -> t.suite === :dev, TESTS) > 5
    @test all(t -> t.suite in (:unit, :dev), TESTS)
    # Each file of `module Compiler` is an area named as the file is.
    compiler_areas = Set(Symbol(first(splitext(f)))
                         for f in readdir(joinpath(dirname(@__DIR__), "src", "Builder", "Compiler")) if endswith(f, ".jl"))
    @test length(compiler_areas) >= 20
    known_areas = union(Set([:build, :dwarf, :c, :cpp, :dialect, :graph, :rust, :pipeline]), compiler_areas)
    @test all(t -> !isempty(t.areas) && issubset(Set(t.areas), known_areas), TESTS)
    @test all(f -> issubset(Set(f.areas), known_areas), FIXTURES)
    jobs = Set(vcat(["fixture:" * f.name for f in FIXTURES], [t.file for t in TESTS]))
    @test all(t -> all(a -> a in jobs, t.after), TESTS)
    @test all(t -> all(l -> isdir(joinpath(@__DIR__, l)), t.locks), TESTS)
    @test all(f -> isdir(joinpath(@__DIR__, f.name)) && isfile(joinpath(@__DIR__, f.name, "verify.jl")), FIXTURES)
    # A file that runs after a fixture must also lock it, or it can run beside
    # another job rebuilding that directory.
    @test all(t -> all(a -> !startswith(a, "fixture:") || a[9:end] in t.locks, t.after), TESTS)

    # The suite files delegate to run.jl: none includes a test file directly.
    for suite in ("unit.jl", "devtests.jl", "runtests.jl")
        for line in eachline(joinpath(@__DIR__, suite))
            s = lstrip(line)
            (startswith(s, '#') || !occursin("include(", s)) && continue
            @test (suite, line, any(m -> occursin(r"test_[A-Za-z0-9_]*\.jl", m.match), eachmatch(r"\"[^\"]+\"", s))) ==
                  (suite, line, false)
        end
    end

    # The change map answers for every source file, and the whole-tree paths exist.
    @test areas_of_path("src/Builder/MultiLib/GraphMode.jl") == [:graph]
    @test areas_of_path("src/Builder/Rust/RustABI.jl") == [:rust]
    @test areas_of_path("src/Wrapper/C/GeneratorC.jl") == [:c]
    @test areas_of_path("src/Wrapper/Utils.jl") == [:c, :cpp]
    # Utils.jl's code is in src/Wrapper/Utils/: every file there answers as it does.
    utils_files = readdir(joinpath(dirname(@__DIR__), "src", "Wrapper", "Utils"))
    @test length(utils_files) >= 10
    for file in utils_files
        @test (file, areas_of_path("src/Wrapper/Utils/" * file)) == (file, [:c, :cpp])
    end
    @test areas_of_path("src/Builder/Compiler.jl") == [:dwarf, :build, :c, :cpp]
    # A file of `module Compiler` is its own area and `:pipeline` (the three
    # parser files `:dwarf` too), never the folder rule of src/Builder/
    # (`:build`) and never every area, as the one file was.
    @test areas_of_path("src/Builder/Compiler/ForcedUnit.jl") == [:ForcedUnit, :pipeline]
    @test areas_of_path("src/Builder/Compiler/ParseDwarfDump.jl") == [:ParseDwarfDump, :dwarf, :pipeline]
    for area in compiler_areas
        a = areas_of_path("src/Builder/Compiler/$area.jl")
        @test (area, a[1], :pipeline in a, issubset(a, known_areas)) == (area, area, true, true)
        # A change to the file selects a test of its own, not the fixtures alone.
        @test (area, any(t -> area in t.areas, TESTS)) == (area, true)
    end
    @test all(f -> :pipeline in f.areas, FIXTURES)
    @test areas_of_path("src/Runtime/CxxObjects.jl") == [:c, :cpp]
    @test areas_of_path("src/Runtime/RustRuntime.jl") == [:rust]
    # A file the map names one by one is a file: moved without its entry, it
    # falls to its new folder's rule and nothing says so.
    for listed in (GRAPH_FILES, DWARF_FILES, DWARF_READER_FILES, RUST_FILES), rel in listed
        @test (rel, isfile(joinpath(dirname(@__DIR__), rel))) == (rel, true)
    end
    @test areas_of_path("src/Builder/LibDW.jl") == [:dwarf, :build]
    # A change to a file selects the tests written for it. Under src/Builder/
    # (`:build`) the AOT stage and the libdw reader selected neither of theirs.
    for (rel, own) in (("src/IRGen/ThunkBuilder.jl", "test_aot_thunks.jl"),
                       ("src/IRGen/ThunkBuilder.jl", "test_thunk_manifest.jl"),
                       ("src/Builder/LibDW.jl", "test_libdw_reader.jl"),
                       ("src/Builder/LibDW.jl", "test_libdw_dwarf_live.jl"),
                       ("src/Wrapper/ClangJLBridge.jl", "test_header_enum_provenance.jl"),
                       ("src/Wrapper/ClangJLBridge.jl", "test_header_enums_live.jl"))
        @test (rel, isfile(joinpath(dirname(@__DIR__), rel))) == (rel, true)
        entry = filter(t -> t.file == own, TESTS)
        @test (own, length(entry)) == (own, 1)
        @test (rel, own, !isempty(entry) && !isempty(intersect(entry[1].areas, areas_of_path(rel)))) == (rel, own, true)
    end
    @test areas_of_path("Project.toml") === :all
    @test areas_of_path("docs/src/index.md") == Symbol[]
    for (root, _, files) in walkdir(joinpath(dirname(@__DIR__), "src")), f in files
        endswith(f, ".jl") || continue
        rel = replace(relpath(joinpath(root, f), dirname(@__DIR__)), '\\' => '/')
        a = areas_of_path(rel)
        @test (rel, a === :all || (a isa Vector && !isempty(a))) == (rel, true)
    end
end

# ── The files of `module Compiler` a test can reach ──────────────────────────
# Each file of src/Builder/Compiler/ is an area (test/suites.jl), and a change
# to one selects the tests that list it. Which files a test's own calls can
# reach is a fact of the sources: the functions of the module the test names
# (through `RepliBuild.Compiler` or a name bound to it), and everything those
# reference in the module, by name. An entry that leaves such a file out is
# not selected when that file changes, and nothing else would say so.
@testset "A test lists the Compiler files its calls can reach" begin
    dir = joinpath(dirname(@__DIR__), "src", "Builder", "Compiler")
    signame(ex) = ex isa Symbol ? ex :
                  ex isa Expr && ex.head in (:call, :where, :(::), :curly) ? signame(ex.args[1]) : nothing
    function defined(ex)                      # the name a top-level form defines
        ex isa Expr || return nothing
        ex.head in (:function, :(=)) && return signame(ex.args[1])
        ex.head === :macrocall && return defined(ex.args[end])
        ex.head === :const && return defined(ex.args[1])
        ex.head === :struct || return nothing
        n = ex.args[2]
        return signame(n isa Expr && n.head === :(<:) ? n.args[1] : n)
    end
    symbols!(s, ex) = (ex isa Symbol ? push!(s, ex) : ex isa Expr ? foreach(a -> symbols!(s, a), ex.args) :
                       ex isa QuoteNode ? symbols!(s, ex.value) : nothing; s)
    area_of = Dict{Symbol,Symbol}()           # a name of the module => its file's area
    refs = Dict{Symbol,Set{Symbol}}()         # a name => the names its definitions mention
    for f in readdir(dir)
        endswith(f, ".jl") || continue
        for ex in Meta.parseall(read(joinpath(dir, f), String)).args
            n = defined(ex)
            n === nothing && continue
            area_of[n] = Symbol(first(splitext(f)))
            symbols!(get!(refs, n, Set{Symbol}()), ex)
        end
    end
    @test length(area_of) > 300
    function reached(names)                   # the areas of everything `names` can reach
        seen = Set{Symbol}(); todo = collect(names)
        while !isempty(todo)
            n = pop!(todo)
            (n in seen || !haskey(area_of, n)) && continue
            push!(seen, n)
            append!(todo, refs[n])
        end
        return Set(area_of[n] for n in seen)
    end
    function named(path)                      # the module's names a test file reaches for
        ast = Meta.parseall(read(path, String))
        aliases = Set{Symbol}([:Compiler])
        function bind(ex)
            ex isa Expr || return
            ex.head === :(=) && ex.args[1] isa Symbol && ex.args[2] isa Expr && ex.args[2].head === :. &&
                ex.args[2].args[end] == QuoteNode(:Compiler) && push!(aliases, ex.args[1])
            foreach(bind, ex.args)
        end
        bind(ast)
        names = Set{Symbol}()
        function walk(ex)
            ex isa Expr || return
            if ex.head === :. && length(ex.args) == 2 && ex.args[2] isa QuoteNode && ex.args[2].value isa Symbol
                base = ex.args[1]
                ((base isa Symbol && base in aliases) ||
                 (base isa Expr && base.head === :. && base.args[end] == QuoteNode(:Compiler))) &&
                    haskey(area_of, ex.args[2].value) && push!(names, ex.args[2].value)
            end
            foreach(walk, ex.args)
        end
        walk(ast)
        return names
    end

    # The two groups the list names are what they say.
    @test Set(PARSER) == reached([:parse_dwarf_dump])
    @test Set(PIPELINE) == reached([:compile_project])

    naming = 0
    for t in TESTS
        names = named(joinpath(@__DIR__, t.file))
        isempty(names) && continue
        naming += 1
        left_out = sort!(collect(setdiff(reached(names), t.areas)))
        @test (t.file, left_out) == (t.file, Symbol[])
    end
    # The loop ran: about a third of the files name a function of the module.
    @test naming >= 100

    # What it is for: a change to one file of the module selects the files that
    # list it and the fixtures, where a change to the one file selected nearly
    # every job that builds anything.
    for suite in (:unit, :dev)
        jobs = RUNNER.suite_jobs(suite)
        picked(path) = Set(j.id for j in first(RUNNER.select_changed(jobs, [path])))
        forced = picked("src/Builder/Compiler/ForcedUnit.jl")
        header = picked("src/Builder/Compiler.jl")
        @test (suite, !isempty(forced), length(forced) < length(header) ÷ 3) == (suite, true, true)
        @test (suite, issubset(forced, header)) == (suite, true)
        suite === :dev || continue
        @test "test_inline_ctors_live.jl" in forced && "test_default_args_live.jl" in forced
        @test all(f -> "fixture:" * f.name in forced, FIXTURES)
        @test !("test_registry_local_first.jl" in forced) && !("test_cstring_params_live.jl" in forced)
        @test picked("src/Builder/Compiler/DwarfRecords.jl") ⊇
              Set(j.id for j in jobs if :dwarf in j.areas || :DwarfRecords in j.areas)
    end
end

# ── A change to the test list selects the tests it lists ─────────────────────
# test/suites.jl is a path everything depends on, and every change that adds
# a test adds a line to it, so `--changed` ran every job of a suite for a
# one-function fix (2026-12-13). A change that only adds or edits entries of
# TESTS selects those files; anything else in the file still selects everything.
@testset "A change to test/suites.jl that only lists tests selects those tests" begin
    before = join(["const X = 1",
                   "const TESTS = TestFile[",
                   "    T(\"test_a.jl\", :unit, [:c]),",
                   "    # a comment",
                   "    T(\"test_b.jl\", :dev, [:cpp], locks = [\"b_test\"]),",
                   "    T(joinpath(\"fx\", \"test_c.jl\"), :dev, [:cpp]),",
                   "]",
                   "f(x) = x + 1",
                   ""], "\n")
    changed(after) = suites_entries_changed(before, after)
    sub(pair) = (@assert occursin(first(pair), before); replace(before, pair))
    b_entry = "T(\"test_b.jl\", :dev, [:cpp], locks = [\"b_test\"])"

    # The same code, however it is written: nothing to run.
    @test changed(before) == String[]
    @test changed(sub("    # a comment" => "    # another comment\n\n    # and one more")) == String[]
    @test changed(sub(b_entry => "T(\"test_b.jl\", :dev, [:cpp],\n      locks = [\"b_test\"])")) == String[]
    @test changed(sub(b_entry => "T(\"test_b.jl\",:dev,[:cpp],locks=[\"b_test\"])")) == String[]

    # A new entry and an edited one select their files; a removed one selects nothing.
    @test changed(sub("    # a comment" => "    T(\"test_d.jl\", :dev, [:build]),")) == ["test_d.jl"]
    @test changed(sub("T(\"test_a.jl\", :unit, [:c])" => "T(\"test_a.jl\", :unit, [:c, :cpp])")) == ["test_a.jl"]
    @test changed(sub("T(\"test_a.jl\", :unit, [:c])" => "T(\"test_a.jl\", :dev, [:c])")) == ["test_a.jl"]
    @test changed(sub(b_entry => "T(\"test_b.jl\", :dev, [:cpp], locks = [\"b_test\", \"c_test\"])")) == ["test_b.jl"]
    @test changed(sub(b_entry => "T(\"test_b.jl\", :dev, [:cpp], locks = [\"b_test\"], timeout = 60)")) == ["test_b.jl"]
    @test changed(sub("[:cpp]),\n]" => "[:build]),\n    T(\"test_z.jl\", :unit, [:c]),\n]")) ==
          [joinpath("fx", "test_c.jl"), "test_z.jl"]
    @test changed(sub("    T(\"test_a.jl\", :unit, [:c]),\n" => "")) == String[]

    # Anything else that moves in the file selects everything (`nothing`).
    @test changed(sub("const X = 1" => "const X = 2")) === nothing
    @test changed(sub("f(x) = x + 1" => "f(x) = x + 2")) === nothing
    @test changed(before * "g() = 0\n") === nothing
    @test changed(sub("const TESTS = TestFile[" => "const TESTS = Any[")) === nothing
    # ... and so does a list this reading does not understand, on either side.
    @test changed(sub("T(\"test_a.jl\", :unit, [:c])" => "TestFile(\"test_a.jl\", :unit, [:c], [], [], 1)")) === nothing
    @test changed(sub("T(\"test_a.jl\", :unit, [:c])" => "T(name, :unit, [:c])")) === nothing
    @test changed(sub("T(\"test_a.jl\", :unit, [:c])" => "T(\"test_b.jl\", :unit, [:c])")) === nothing   # listed twice
    @test changed(sub("f(x) = x + 1" => "f(x) = (")) === nothing                                          # does not parse
    @test changed("const X = 1\n") === nothing
    @test suites_entries_changed("const X = 1\n", before) === nothing
    @test changed(before * "const TESTS = TestFile[]\n") === nothing

    # The real file is read whole: every entry of TESTS, under the name the
    # runner knows its job by. A list written in a shape this does not read
    # would select everything again, silently.
    real = read(joinpath(@__DIR__, "suites.jl"), String)
    parts = _suites_parts(real)
    @test parts !== nothing
    @test length(parts.entries) == length(TESTS) > 100
    @test Set(keys(parts.entries)) == Set(t.file for t in TESTS)
    @test suites_entries_changed(real, real) == String[]
    first_entry = "const TESTS = TestFile[\n"
    @test count(first_entry, real) == 1
    @test suites_entries_changed(real, replace(real, first_entry =>
              first_entry * "    # a new test\n    T(\"test_made_up.jl\", :dev, [:cpp],\n      locks = [\"made_up_test\"]),\n")) ==
          ["test_made_up.jl"]
    @test suites_entries_changed(real, replace(real, "const EXPERIMENTAL = [" => "const EXPERIMENTAL = [\"x.jl\", ")) === nothing

    # The runner acts on it: the listed files, with whatever the other changed
    # paths select, and everything when the list was not read or another
    # everything-path moved.
    runner = RUNNER
    jobs = runner.suite_jobs(:dev)
    ids(sel) = [j.id for j in sel]
    listed = ["test_tls_globals_live.jl"]
    @test listed[1] in ids(jobs)
    (sel, why) = runner.select_changed(jobs, ["test/suites.jl"])
    @test length(sel) == length(jobs) > 50 && occursin("everything", why)
    (sel, why) = runner.select_changed(jobs, ["test/suites.jl"]; listed = listed)
    @test ids(sel) == listed
    @test occursin("entries alone", why)
    @test isempty(first(runner.select_changed(jobs, ["test/suites.jl"]; listed = String[])))
    graph = [j.id for j in jobs if :graph in j.areas]
    @test !isempty(graph) && !(listed[1] in graph)
    (sel, _) = runner.select_changed(jobs, ["src/Builder/MultiLib/GraphMode.jl", "test/suites.jl"]; listed = listed)
    @test Set(ids(sel)) == Set(vcat(graph, listed))
    @test length(first(runner.select_changed(jobs, ["Project.toml", "test/suites.jl"]; listed = listed))) == length(jobs)
    @test length(first(runner.select_changed(jobs, ["test/run.jl", "test/suites.jl"]; listed = listed))) == length(jobs)
    # The list is not among the changed paths: nothing is read, nothing asked of git.
    @test runner.listed_changes("no-such-ref", ["src/Builder/MultiLib/GraphMode.jl"]) === nothing
end

# ── Every source file starts the suites on a pull request ────────────────────
# A workflow runs on a pull request only for the paths its `pull_request:`
# trigger lists. tier2-linux.yml listed the folders of src/ one by one, so the
# runtime modules, moved into src/Runtime/ on 2026-12-11, started no dev suite
# and every check of that move was green. The filters are read from the
# workflow files here and matched against what is on disk, so a list that
# leaves a file out fails by naming the file.

# The `paths:` of one trigger of a workflow (`pull_request`, `push`), written
# as a block list or as an inline one.
function trigger_paths(text, trigger)
    lines = split(text, '\n')
    indent(l) = length(l) - length(lstrip(l))
    unquote(s) = String(strip(s, ['\'', '"', ' ']))
    at = findfirst(l -> strip(l) == trigger * ":", lines)
    paths = String[]
    at === nothing && return paths
    collecting = false
    for l in lines[at+1:end]
        s = strip(l)
        (isempty(s) || startswith(s, '#')) && continue
        indent(l) <= indent(lines[at]) && break     # the trigger's block ended
        if startswith(s, "paths:")
            rest = strip(s[7:end])
            startswith(rest, '[') &&
                return [unquote(x) for x in split(strip(rest, ['[', ']']), ',')]
            collecting = true
        elseif collecting && startswith(s, "- ")
            push!(paths, unquote(s[3:end]))
        elseif collecting
            break                                   # the next key of the trigger
        end
    end
    return paths
end

@testset "Every source file starts the suites on a pull request" begin
    pull_request_paths(text) = trigger_paths(text, "pull_request")
    # GitHub's filter patterns: `**` crosses directories, `*` stays in one.
    filter_regex(p) = Regex("^" * replace(p, r"\*\*|\*|[^\w/*-]" =>
        m -> m == "**" ? ".*" : m == "*" ? "[^/]*" : "\\" * m) * "\$")
    covers(patterns, rel) = any(p -> occursin(filter_regex(p), rel), patterns)

    # The two readers, on both ways of writing the list and on the list that
    # had the gap.
    @test pull_request_paths("on:\n  push:\n    paths: ['docs/**']\n  pull_request:\n" *
                             "    paths: ['src/**', \"Project.toml\"]\n") == ["src/**", "Project.toml"]
    @test pull_request_paths("on:\n  pull_request:\n    branches:\n      - main\n    # why\n" *
                             "    paths:\n      - 'src/*.jl'\n\n      - 'test/**'\n    types: [opened]\n" *
                             "\njobs:\n  - 'no'\n") == ["src/*.jl", "test/**"]
    @test pull_request_paths("on:\n  push:\n    paths: ['src/**']\n") == String[]
    listed = ["src/mlir/**", "src/IRGen/**", "src/Builder/**", "src/Wrapper/**", "src/Debug/**", "src/*.jl"]
    @test covers(listed, "src/RepliBuild.jl")
    @test covers(listed, "src/Wrapper/Cpp/GeneratorCpp.jl")
    @test !covers(listed, "src/Runtime/CxxObjects.jl")
    @test !covers(["src/*.jl", "Project.toml"], "src/Builder/Compiler.jl")
    @test !covers(["Project.toml"], "Project_toml")
    @test covers(["src/**"], "src/Runtime/CxxObjects.jl")

    # What the suites test: every file under src/, every listed test file and
    # the dependencies.
    root = dirname(@__DIR__)
    starters = ["Project.toml"]
    for (dir, _, files) in walkdir(joinpath(root, "src")), f in files
        push!(starters, replace(relpath(joinpath(dir, f), root), '\\' => '/'))
    end
    @test count(startswith("src/"), starters) > 50      # walkdir found the sources
    append!(starters, ["test/" * replace(t.file, '\\' => '/') for t in TESTS])
    for workflow in ("test.yml", "tier2-linux.yml")
        file = joinpath(root, ".github", "workflows", workflow)
        @test (workflow, isfile(file)) == (workflow, true)
        isfile(file) || continue
        patterns = pull_request_paths(read(file, String))
        @test (workflow, length(patterns) >= 3) == (workflow, true)
        @test (workflow, filter(rel -> !covers(patterns, rel), starters)) == (workflow, String[])
    end
end

# ── A pull request runs the whole dev suite on one cell ──────────────────────
# tier2-linux.yml ran the whole dev suite on every cell of its matrix for every
# pull request: about an hour four times over, and a red cell did not say
# whether the change or the toolchain was at fault. A pull request now runs the
# whole suite on one cell and the toolchain set on the others (test/suites.jl:
# `toolchain = true`, and the fixtures); main runs every cell whole after a
# merge. What can silently undo that is held here: a full cell that is no cell
# of the matrix (a Julia bumped in one place), a part of the whole suite that no
# job runs, a push trigger whose paths are not the pull request's, and a set
# that grows into the suite.
@testset "A pull request runs the whole dev suite on one cell, the toolchain set on the others" begin
    dev = [t for t in TESTS if t.suite === :dev]
    set = [t for t in TESTS if t.toolchain]
    @test all(t -> t.suite === :dev, set)                 # the unit suite has no toolchain
    @test 20 <= length(set) <= length(dev) ÷ 2            # a set, and not the suite
    # A toolchain file runs after fixtures (always in the set) or files of the set.
    names = Set(t.file for t in set)
    @test all(t -> all(a -> startswith(a, "fixture:") || a in names, t.after), set)

    # The runner: every fixture is in the set, `--toolchain` selects the set
    # and nothing else, and narrows what another selection picked.
    jobs = RUNNER.suite_jobs(:dev)
    expected = [j.id for j in jobs if startswith(j.id, "fixture:") || j.id in names]
    @test [j.id for j in jobs if j.toolchain] == expected
    @test count(startswith("fixture:"), expected) == length(FIXTURES) > 0
    @test !any(j -> j.toolchain, RUNNER.suite_jobs(:unit))
    @test !any(j -> j.toolchain, RUNNER.suite_jobs(:pkg))
    function listed(args)
        mktemp() do path, io
            status = redirect_stdout(() -> RUNNER.main(args), io)
            close(io)
            (status, [String(strip(first(split(l, "  (after")))) for l in eachline(path) if startswith(l, "  ")])
        end
    end
    @test listed(["dev", "--toolchain", "--list"]) == (0, expected)
    @test listed(["dev", "--list"]) == (0, [j.id for j in jobs])
    @test listed(["dev", "--toolchain", "--area=graph", "--list", "--no-deps"]) == (0, String[])
    @test listed(["unit", "--toolchain", "--list"]) == (0, String[])
    dialect = [j.id for j in jobs if j.toolchain && :dialect in j.areas]
    @test !isempty(dialect) && length(dialect) < length(expected)
    @test listed(["dev", "--toolchain", "--area=dialect", "--list", "--no-deps"]) == (0, dialect)

    # The workflow. Read as text, like the path filters above.
    wf = read(joinpath(dirname(@__DIR__), ".github", "workflows", "tier2-linux.yml"), String)
    # The full cell is a cell: both of its values are in the lists the jobs are
    # made from.
    value(key) = (m = match(Regex("^\\s*" * key * ":\\s*(['\"])(.*)\\1\\s*\$", "m"), wf); m === nothing ? "" : String(m[2]))
    list(key) = [String(strip(x, ['"', ' '])) for x in split(strip(value(key), ['[', ']']), ','; keepempty = false)]
    llvms, julias, shards = list("ALL_LLVM"), list("ALL_JULIA"), parse(Int, value("SHARDS"))
    full = (value("FULL_LLVM"), value("FULL_JULIA"))
    @test length(llvms) >= 2 && length(julias) >= 2 && shards >= 1
    @test (full, full[1] in llvms, full[2] in julias) == (full, true, true)
    # ... the newest of each, so the rule needs no second reading when a version moves.
    @test full == (last(sort(llvms; by = x -> parse(Int, x))), last(sort(julias; by = VersionNumber)))

    # The jobs each event gets, from the workflow's own script: one line
    # `llvm julia suite part/parts` per job.
    script = let lines = split(wf, '\n'), at = findfirst(l -> strip(l) == "id: cells", lines)
        @test at !== nothing
        from = at + findfirst(l -> strip(l) == "run: |", lines[at+1:end])
        body = Iterators.takewhile(l -> isempty(strip(l)) || startswith(l, "          "), lines[from+1:end])
        join((chopprefix(l, "          ") for l in body), "\n")
    end
    @test occursin("\"cells=\$cells\" >> \"\$GITHUB_OUTPUT\"", script)
    whole(cells) = ["$l $j whole $k/$shards" for (l, j) in cells for k in 1:shards]
    every = [(l, j) for l in llvms for j in julias]
    if !Sys.iswindows() && Sys.which("bash") !== nothing && Sys.which("jq") !== nothing
        function planned(event; llvm = "", julia = "")
            mktempdir() do dir
                out = joinpath(dir, "out")
                env = ["EVENT" => event, "ONE_LLVM" => llvm, "ONE_JULIA" => julia, "GITHUB_OUTPUT" => out]
                append!(env, [k => value(k) for k in ("ALL_LLVM", "ALL_JULIA", "FULL_LLVM", "FULL_JULIA", "SHARDS")])
                run(pipeline(addenv(`bash -eo pipefail -c $script`, env...); stdout = devnull))
                cells = chopprefix(strip(read(out, String)), "cells=")
                readlines(pipeline(IOBuffer(cells), `jq -r '.[] | "\(.llvm) \(.julia) \(.suite) \(.part)/\(.parts)"'`))
            end
        end
        @test sort(planned("push")) == sort(whole(every))
        @test sort(planned("workflow_dispatch")) == sort(whole(every))
        @test planned("workflow_dispatch"; llvm = llvms[1], julia = julias[1]) == whole([(llvms[1], julias[1])])
        @test sort(planned("pull_request")) ==
              sort(vcat(whole([full]), ["$l $j toolchain 1/1" for (l, j) in every if (l, j) != full]))
    else
        @test_skip "the workflow's job list: no bash or jq here"
    end
    # Each job runs what the list says, and only the toolchain jobs narrow.
    code = replace(wf, r"^\s*#.*$"m => "")
    @test count("--toolchain", code) == 1
    @test occursin("include: \${{ fromJSON(needs.plan.outputs.cells) }}", code)
    @test occursin("SUITE: \${{ matrix.suite }}", code) && occursin("SHARD: \${{ matrix.part }}/\${{ matrix.parts }}", code)
    @test occursin(r"if \[ \"\$SUITE\" = \"toolchain\" \]; then\s*\n\s*echo \"args=--toolchain --shard=\$SHARD\"", code)
    @test occursin(r"else\s*\n\s*echo \"args=--shard=\$SHARD\"", code)
    @test occursin("run: julia --project=. test/devtests.jl \${{ steps.scope.outputs.args }}", code)
    # Two parts of a cell never upload under one name.
    @test occursin(r"name: tier2-linux-.*matrix\.part \}\}of\$\{\{ matrix\.parts \}\}", code)
    # main runs it whole after a merge, for the paths a pull request runs for.
    @test occursin(r"^  push:\s*\n(?:\s*#.*\n)*\s*branches: \[main\]"m, wf)
    @test trigger_paths(wf, "push") == trigger_paths(wf, "pull_request")
    @test length(trigger_paths(wf, "push")) >= 3
end

# ── The parts of a suite are the suite ───────────────────────────────────────
# CI runs the dev suite as several jobs (`--shard=k/n`, test/shards.jl). A file
# in no part is a test that silently never runs, and a file apart from the
# fixture it reads fails only there.
@testset "The parts of a selection are the selection" begin
    dev = RUNNER.suite_jobs(:dev)
    selections = ["dev" => dev, "toolchain" => RUNNER.with_deps(filter(j -> j.toolchain, dev), dev),
                  "unit" => RUNNER.suite_jobs(:unit)]
    ids(jobs) = [j.id for j in jobs]
    for (name, jobs) in selections, n in 1:4
        parts = [RUNNER.shard_jobs(jobs, k, n) for k in 1:n]
        # Every job in exactly one part, each part in the list's order.
        @test (name, n, sort(reduce(vcat, ids.(parts)))) == (name, n, sort(ids(jobs)))
        @test all(p -> ids(p) == filter(in(Set(ids(p))), ids(jobs)), parts)
        @test (name, n, any(isempty, parts)) == (name, n, false)
        # What a job runs after is in its part, and a fixture that some file
        # reads is in no part without one.
        for p in parts, j in p
            @test issubset(j.after, ids(p))
            readers = [x.id for x in jobs if j.id in x.after]
            isempty(readers) || @test (j.id, n, issubset(readers, ids(p))) == (j.id, n, true)
        end
        # The names decide, not the order they come in.
        where_ = RUNNER.shard_of(jobs, n)
        for other in (reverse(jobs), jobs[sortperm([RUNNER.name_hash("shuffle" * j.id) for j in jobs])])
            @test ids(other) != ids(jobs)
            @test RUNNER.shard_of(other, n) == where_
        end
    end

    # A new test file moves no other one.
    new = RUNNER.Job("test_made_up.jl", "test/test_made_up.jl", String[], String[], String[], [:c], 1, false)
    for n in 2:4
        before, after = RUNNER.shard_of(dev, n), RUNNER.shard_of(vcat(dev, new), n)
        @test pop!(after, new.id) in 1:n
        @test after == before
    end
    # The hash is this number everywhere (FNV-1a's published value for "a").
    @test RUNNER.name_hash("a") == 0xaf63dc4c8601ec8c >> 32

    # The table names jobs that exist, and the parts are near each other by it.
    @test issubset(keys(RUNNER.SHARD_SECONDS), ids(dev))
    seconds(p) = sum(j -> get(RUNNER.SHARD_SECONDS, j.id, RUNNER.SHARD_DEFAULT_SECONDS), p)
    halves = [seconds(RUNNER.shard_jobs(dev, k, 2)) for k in 1:2]
    @test maximum(halves) < 1.5 * minimum(halves)

    # The option: what it lists, after the other options, and what it refuses.
    function listed(args)
        mktemp() do path, io
            redirect_stdout(() -> RUNNER.main(args), io)
            close(io)
            [String(strip(first(split(l, "  (after")))) for l in eachline(path) if startswith(l, "  ")]
        end
    end
    for narrow in (String[], ["--toolchain"], ["--area=c"])
        all_ = listed(["dev", narrow..., "--list"])
        parts = [listed(["dev", narrow..., "--shard=$k/2", "--plan"]) for k in 1:2]
        @test !any(isempty, parts) && isempty(intersect(parts...))
        @test sort(vcat(parts...)) == sort(all_)
    end
    for bad in ("0/2", "3/2", "1", "1/0", "a/b", "")
        @test_throws ErrorException RUNNER.parse_args(["dev", "--shard=$bad"])
    end
end

# ── No included file can end the suite early ─────────────────────────────────
# `exit(0)` inside an `include` ends the whole run with a SUCCESS status: every
# file after it silently never runs and the suite still reports green. Six
# toolchain files used it as their "libJLCS not built" skip, and
# test_mlir_templates.jl ran first in the libJLCS group, so a machine without
# the dialect skipped most of devtests and passed. They wrap their body in
# `if requires(...)` now (test/support/TestSupport.jl).
#
# Checked on the parsed AST, not the text: a subprocess driver held in a string
# literal (test_jlcs_invariants.jl has two) legitimately calls `exit`, and a
# comment explaining this rule mentions it. What counts is code that runs at
# include time — top level, testset bodies, `if`/`let`/`for`/`try` blocks and
# `do` blocks — not the body of a function, macro or lambda.

@testset "No include-time exit in a suite-included file" begin
    # Full paths, from every quoted segment of an include line:
    # include(joinpath(TEST_DIR, "callback_test", "test_exceptions.jl")).
    function included_paths(suite)
        paths = String[]
        for line in eachline(suite)
            s = lstrip(line)
            (startswith(s, '#') || !occursin("include(", s)) && continue
            parts = [m.captures[1] for m in eachmatch(r"\"([^\"]+)\"", s)]
            (isempty(parts) || !endswith(parts[end], ".jl")) && continue
            push!(paths, joinpath(@__DIR__, parts...))
        end
        return paths
    end

    is_exit(f) = f === :exit || f == :(Base.exit)
    is_short_def(ex) = ex.head === :(=) && ex.args[1] isa Expr &&
        (ex.args[1].head in (:call, :where) ||
         (ex.args[1].head === :(::) && ex.args[1].args[1] isa Expr &&
          ex.args[1].args[1].head === :call))

    # Walks in source order, carrying the last LineNumberNode so a hit names
    # its line. Returns that line.
    function exits!(hits, ex, line)
        ex isa LineNumberNode && return ex.line
        ex isa Expr || return line
        (ex.head in (:function, :macro, :->, :quote) || is_short_def(ex)) && return line
        if ex.head === :do
            # `f() do x … end` runs its lambda now; scan the body, not the head.
            line = exits!(hits, ex.args[1], line)
            return exits!(hits, ex.args[2].args[2], line)
        end
        ex.head === :call && is_exit(ex.args[1]) && push!(hits, line)
        for a in ex.args
            line = exits!(hits, a, line)
        end
        return line
    end

    function include_time_exits(src::AbstractString)
        ast = Meta.parseall(src)
        bad = filter(a -> a isa Expr && a.head in (:incomplete, :error), ast.args)
        isempty(bad) || error("does not parse: $(first(bad))")
        hits = Int[]
        exits!(hits, ast, 0)
        return hits
    end

    # The walker itself, on shapes whose answer is known. Without these the
    # empty result below could just mean the walk never reached anything.
    @test include_time_exits("exit(0)") == [1]
    @test include_time_exits("if !ok\n    @info \"skip\"\n    exit(0)\nend") == [3]
    @test include_time_exits("@testset \"t\" begin\n  Base.exit(1)\nend") == [2]
    @test include_time_exits("mktempdir() do d\n  exit(0)\nend") == [2]
    @test isempty(include_time_exits("f() = exit(0)"))
    @test isempty(include_time_exits("function g()\n exit(1)\nend"))
    @test isempty(include_time_exits("h = x -> exit(x)"))
    @test isempty(include_time_exits("d = \"\"\"\nexit(3)\n\"\"\""))
    @test isempty(include_time_exits("# exit(0)"))

    # Every file a suite runs: the listed test files, the fixture driver and the
    # runner (run.jl's own `exit` is at top level by design, so it is checked
    # for include-time exits in its functions only through the AST walk below;
    # its one top-level call is the entry point and is excluded).
    files = unique(vcat([joinpath(@__DIR__, t.file) for t in TESTS],
                        [joinpath(@__DIR__, "support", "fixture.jl")],
                        included_paths(joinpath(@__DIR__, "runtests.jl"))))
    # The selection tests above load run.jl for its functions, which puts it
    # among this file's includes. Its entry point is its one include-time
    # exit, behind PROGRAM_FILE and RUN_JL_AS_LIBRARY: exactly one, and no other.
    runner_file = joinpath(@__DIR__, "run.jl")
    @test length(include_time_exits(read(runner_file, String))) == 1
    filter!(f -> f != runner_file, files)
    # A path that does not resolve means the reconstruction is wrong, and a
    # file it cannot read is a file it silently did not check.
    @test all(isfile, files)
    @test length(files) > 40

    offenders = Dict{String,Vector{Int}}()
    for f in filter(isfile, files)
        hits = include_time_exits(read(f, String))
        isempty(hits) || (offenders[relpath(f, @__DIR__)] = hits)
    end
    isempty(offenders) || @warn "Include-time exit — use `if requires(...)` from test/support/TestSupport.jl" offenders
    @test isempty(offenders)
end

# ── Every test import is declared, so `Pkg.test()` works ─────────────────────
# `Pkg.test` builds an environment from [deps] plus the [targets] test extras.
# A test file importing anything outside that set loads fine under
# `julia --project=. test/runtests.jl` — the package's own deps are direct there
# — and dies under `Pkg.test()`, which is how CI invokes it. That is exactly
# what happened: test_struct_layout.jl imports Logging, which was neither a dep
# nor an extra, so `Pkg.test()` ran 21 testsets and then errored with
# "Package Logging not found in current path" while the same suite was green
# the way it gets run by hand.
#
# Checking the declaration rather than shelling out to Pkg.test keeps this cheap
# and keeps the failure legible: it names the package and the file.

@testset "Test imports are declared for Pkg.test" begin
    proj = TOML.parsefile(joinpath(dirname(@__DIR__), "Project.toml"))
    deps   = Set(keys(get(proj, "deps", Dict{String,Any}())))
    extras = Set(keys(get(proj, "extras", Dict{String,Any}())))
    target = Set(get(get(proj, "targets", Dict{String,Any}()), "test", String[]))

    # An extra that is not in the test target is not in the test environment.
    @test issubset(target, extras)

    available = union(deps, target, Set(["RepliBuild"]))

    test_files = filter(f -> startswith(f, "test_") && endswith(f, ".jl"),
                        readdir(@__DIR__))
    @test length(test_files) > 10

    undeclared = Dict{String,Vector{String}}()
    for f in test_files
        for line in eachline(joinpath(@__DIR__, f))
            m = match(r"^\s*(?:using|import)\s+([A-Za-z][A-Za-z0-9_]*)", line)
            m === nothing && continue
            pkg = m.captures[1]
            # `using .Foo` / submodules of the package under test are not deps.
            (pkg in available || startswith(pkg, "RepliBuild")) && continue
            push!(get!(() -> String[], undeclared, pkg), f)
        end
    end

    isempty(undeclared) || @warn "Imported by tests but absent from [deps] and [targets].test — Pkg.test() will fail" undeclared
    @test isempty(undeclared)

    # The scan must actually be finding imports, or the assert above is vacuous
    # — the same "asserting into an empty loop" failure this suite guards
    # elsewhere.
    seen = Set{String}()
    for f in test_files, line in eachline(joinpath(@__DIR__, f))
        m = match(r"^\s*(?:using|import)\s+([A-Za-z][A-Za-z0-9_]*)", line)
        m === nothing || push!(seen, m.captures[1])
    end
    @test "Test" in seen
    @test length(seen) >= 5
end
