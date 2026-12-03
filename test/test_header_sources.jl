# =============================================================================
# Headers compiled as a unit of their own: `[compile] header_sources` (2026-12-02)
#
# A header that DEFINES functions with external linkage is an implementation
# file for one translation unit (Clipper2's `clipper.export.h`, its C API).
# None of the library's own sources includes it, and the Hub compiled a file
# of two `#include`s per such package. `[compile] header_sources` lists the
# headers, in order, and the build compiles one generated unit of them
# (Compiler.generate_header_sources); no other generated unit includes one.
#
# Toolchain-free: the key's way through the config (load, save, the default,
# forced re-discovery, what load refuses), the unit's text and file name, and
# how a record's header is recognised as a header source.
# test_header_sources_live.jl builds test/header_sources_test as C and as C++.
# =============================================================================

using Test
using RepliBuild
using TOML

const _HU = RepliBuild.Compiler
const _HUC = RepliBuild.ConfigurationManager

@testset "[compile] header_sources" begin

    @testset "the key loads, saves, defaults to empty and survives discover(force=true)" begin
        mktempdir() do dir
            toml = joinpath(dir, "replibuild.toml")
            write(toml, """
            [project]
            name = "hu"

            [compile]
            header_sources = ["lib/clipper.h", " lib/clipper.export.h "]

            [wrap]
            language = "cpp"
            """)
            cfg = _HUC.load_config(toml)
            # Include spellings: never rooted against the project folder.
            @test cfg.compile.header_sources == ["lib/clipper.h", "lib/clipper.export.h"]
            _HUC.save_config(cfg)
            @test TOML.parsefile(toml)["compile"]["header_sources"] == ["lib/clipper.h", "lib/clipper.export.h"]
            @test _HUC.load_config(toml).compile.header_sources == ["lib/clipper.h", "lib/clipper.export.h"]
            # Every copy of the config keeps it.
            @test _HUC.with_source_files(cfg, ["x.cpp"]).compile.header_sources == cfg.compile.header_sources
            @test _HUC.with_include_dirs(cfg, ["inc"]).compile.header_sources == cfg.compile.header_sources
            @test _HUC.with_aot_thunks(cfg, true).compile.header_sources == cfg.compile.header_sources
            @test _HUC.merge_compile_flags(cfg, ["-O3"]).compile.header_sources == cfg.compile.header_sources
            write(toml, "[project]\nname = \"hu\"\n")
            cfg0 = _HUC.load_config(toml)
            @test cfg0.compile.header_sources == String[]
            _HUC.save_config(cfg0)
            @test !haskey(get(TOML.parsefile(toml), "compile", Dict()), "header_sources")
        end
        @test ("compile", "header_sources") in RepliBuild.Discovery.PRESERVED_TOML_KEYS
    end

    @testset "load refuses a header listed twice, or also included by every generated unit" begin
        load_err(body) = mktempdir() do dir
            toml = joinpath(dir, "replibuild.toml")
            write(toml, "[project]\nname = \"hu\"\n" * body)
            try _HUC.load_config(toml); nothing catch e; sprint(showerror, e) end
        end
        err = load_err("""
            [compile]
            header_sources = ["lib/a.h", "lib/b.h"]
            [wrap]
            language = "cpp"
            shim_headers = ["lib/core.h", "lib/b.h"]
            """)
        @test err !== nothing && occursin("`lib/b.h` (also in [wrap] shim_headers)", err) &&
              occursin("List it in [compile] header_sources only", err)
        # The spelling is compared without its quotes or angle brackets.
        err = load_err("""
            [compile]
            header_sources = ["lib/a.h"]
            [types]
            template_headers = ["<lib/a.h>"]
            """)
        @test err !== nothing && occursin("`<lib/a.h>` (also in [types] template_headers)", err)
        err = load_err("""
            [compile]
            header_sources = ["lib/a.h", "\\"lib/a.h\\""]
            """)
        @test err !== nothing && occursin("lists `\"lib/a.h\"` twice", err)
        # A Rust project is cargo's.
        err = load_err("""
            [compile]
            header_sources = ["lib/a.h"]
            [rust]
            manifest = "Cargo.toml"
            """)
        @test err !== nothing && occursin("a Rust project is one crate cargo builds", err)
        # A header in neither list loads.
        @test load_err("""
            [compile]
            header_sources = ["lib/a.h"]
            [wrap]
            shim_headers = ["lib/core.h"]
            """) === nothing
    end

    @testset "the unit: one include per header, in the order listed; .c for C, .cpp for C++" begin
        text = _HU._header_sources_text(["clipper2/clipper.h", "<sys/x.h>", "\"q.h\""])
        @test occursin("\n#include \"clipper2/clipper.h\"\n#include <sys/x.h>\n#include \"q.h\"\n", text)
        @test count(l -> startswith(l, "#include"), split(text, '\n')) == 3
        mktempdir() do dir
            toml = joinpath(dir, "replibuild.toml")
            write(toml, "[project]\nname = \"hu\"\n[wrap]\nlanguage = \"c\"\n")
            @test basename(_HU._header_sources_path(_HUC.load_config(toml))) == "replibuild_header_sources.c"
            write(toml, "[project]\nname = \"hu\"\n[wrap]\nlanguage = \"cpp\"\n")
            @test basename(_HU._header_sources_path(_HUC.load_config(toml))) == "replibuild_header_sources.cpp"
        end
        # Not a force TU: compiled with the project's flags and nothing else.
        @test !_HU._is_generated_force_tu("/x/.replibuild_cache/replibuild_header_sources.cpp")
    end

    @testset "a header source is known by its file, whatever the spelling" begin
        mktempdir() do dir
            inc = joinpath(dir, "include")
            mkpath(joinpath(inc, "lib"))
            for f in ("a.h", "b.h", "core.h")
                write(joinpath(inc, "lib", f), "/* $f */\n")
            end
            toml = joinpath(dir, "replibuild.toml")
            write(toml, """
            [project]
            name = "hu"
            [compile]
            include_dirs = ["include"]
            header_sources = ["lib/a.h", "lib/missing.h"]
            [wrap]
            language = "cpp"
            shim_headers = ["lib/core.h"]
            [types]
            template_headers = ["$(escape_string(joinpath(inc, "lib", "a.h")))"]
            """)
            cfg = _HUC.load_config(toml)
            units = _HU._header_source_paths(cfg)
            @test length(units) == 1                         # a header no folder holds resolves to nothing
            # A record's declaration file is an absolute path.
            @test _HU._is_header_source(units, joinpath(inc, "lib", "a.h"))
            @test _HU._is_header_source(units, joinpath(inc, "lib", ".", "a.h"))
            @test !_HU._is_header_source(units, joinpath(inc, "lib", "b.h"))
            @test !_HU._is_header_source(units, "lib/a.h")      # a spelling is not a file
            @test !_HU._is_header_source(Set{String}(), joinpath(inc, "lib", "a.h"))
            # The same file listed by another spelling in an umbrella list: refused at build.
            @test _HU._header_source_overlap(cfg) == [joinpath(inc, "lib", "a.h")]
        end
    end
end
