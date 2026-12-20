# test_wrap_surface_guard.jl — `Compiler.verify_wrap_surface`
#
# The guard asserts that every function metadata calls wrappable is reachable through
# what the generated wrapper will dlsym against. Two tables feed the pipeline —
# `nm -g` for metadata, and the dynamic table for the wrapper — and nothing checked
# that they agree. On ELF that dynamic table is `nm -D`. PE has none: `nm -D` exits
# with "File format has no dynamic symbol table", and the export directory is the
# same question. `dynsym` below asks whichever one this host actually has, which is
# also what `verify_wrap_surface` consults.
#
# The failure this exists for is `-fvisibility=hidden` × `[link] promote_statics`:
# hidden visibility is how a library marks internals, promotion renames hidden
# definitions to `__rb_*` so they drop out of the wrap surface, and that is correct
# until the flag makes EVERY unannotated function hidden — including public API whose
# export macro is a bare `extern` (lua's `LUA_API`). The API is then renamed away and
# the wrapper generates nothing, from a build that succeeded.
#
# Fixture is written at runtime into a tempdir: library-free, three functions, one per
# annotation shape. Nothing tracked, so a fresh clone cannot hit the gitignored-toml
# trap that strands the slice_test suites.
#
# Needs the JLL clang (always present — it is a dependency, not a system toolchain)
# and `nm`. On Windows the oracle also needs GNU objdump, which the build path
# already requires for the export directory.

using Test
using RepliBuild
using JSON

const C = RepliBuild.Compiler
const CM = RepliBuild.ConfigurationManager

# One function per shape the flag distinguishes.
const FIXTURE_C = """
/* Annotated export — the shape 17 of 26 Hub upstreams use. Survives -fvisibility=hidden. */
#define PUB __attribute__((visibility("default")))
PUB int annotated_public(int x) { return x + 1; }

/* Bare `extern` export — lua's LUA_API. PUBLIC API that goes hidden under the flag. */
extern int bare_extern_public(int x);
int bare_extern_public(int x) { return x + 2; }

/* A genuine internal. Correct to hide and promote. */
static int helper(int x) { return x * 3; }
int uses_helper(int x) { return helper(x); }
"""

"""
Build the fixture to a `.so`, optionally under `-fvisibility=hidden`, optionally
running the real static-promotion pass. Returns the `.so` path, or `nothing` if the
toolchain could not produce one (skip rather than fail — this file must not be the
thing that breaks on a host without a linker).
"""
function build_fixture(dir::String; hidden::Bool, promote::Bool)
    src = joinpath(dir, "lib.c")
    write(src, FIXTURE_C)
    tag = (hidden ? "hidden" : "default") * (promote ? "_promoted" : "")
    ll  = joinpath(dir, "lib_$tag.ll")

    flags = ["-S", "-emit-llvm", "-g", "-O2", "-fPIC"]
    hidden && push!(flags, "-fvisibility=hidden")
    (_, rc) = C._clang_for_c_bucket("clang", vcat(flags, ["-o", ll, src]))
    rc == 0 && isfile(ll) || return nothing

    if promote
        out = joinpath(dir, "lib_$(tag)_p.ll")
        C._promote_statics_libllvm(ll, out, "fix") === nothing && return nothing
        ll = out
    end

    so = joinpath(dir, "lib$tag.so")
    (_, rc2) = C._clang_for_c_bucket("clang", ["-shared", "-fPIC", "-o", so, ll])
    rc2 == 0 && isfile(so) ? so : nothing
end

"""Write a `compilation_metadata.json` naming `names` as wrappable functions,
and `stl` as the STL method table (`container => [methods…]`)."""
function write_metadata(dir::String, names::Vector{String};
                        stl::Dict{String,<:Any} = Dict{String,Any}())
    path = joinpath(dir, "compilation_metadata.json")
    open(path, "w") do io
        JSON.print(io, Dict(
            "functions" => [Dict("name" => n, "mangled" => n, "demangled" => n,
                                 "exported" => true) for n in names],
            "stl_methods" => stl,
        ))
    end
    return path
end

"""Minimal shared-library config; the guard reads only `binary.type`."""
function fixture_config(dir::String; binary_type::Symbol=:shared)
    toml = joinpath(dir, "replibuild.toml")
    write(toml, """
    [project]
    name = "wsfix"
    root = "."

    [binary]
    type = "$(binary_type)"
    """)
    return CM.load_config(toml)
end

"""
Names a wrapper can resolve at runtime.

ELF's dynamic symbol table (`nm -D`, version suffixes cut; parsed here rather than
through `C._nm_dynamic_names` so the oracle does not share the guard's parser).
On PE that command is a hard error, and
the export directory — `_pe_exported_names`, the same call `verify_wrap_surface`
makes — is the list `dlsym` will actually see. Using it here is what keeps this
oracle from going green on a fixture the guard is no longer reading.
"""
function dynsym(so::String)
    pe = C._pe_exported_names(so)
    pe !== nothing && return pe
    Set(String(first(split(p[3], '@'))) for p in
        (split(strip(l)) for l in split(read(`nm -D --defined-only $so`, String), '\n'))
        if length(p) >= 3)
end

@testset "verify_wrap_surface" begin
    mktempdir() do dir
        healthy = build_fixture(dir; hidden=false, promote=true)

        if healthy === nothing
            @test_skip "JLL clang could not produce a .so on this host"
        else
            cfg = fixture_config(dir)

            @testset "the fixture reproduces the class" begin
                # Without this the rest of the file could pass against a fixture that
                # stopped exercising anything — the vacuous-green shape.
                syms = dynsym(healthy)
                @test "annotated_public" in syms
                @test "bare_extern_public" in syms
                @test "uses_helper" in syms

                collapsed_so = build_fixture(dir; hidden=true, promote=true)
                @test collapsed_so !== nothing
                csyms = dynsym(collapsed_so)
                # The annotation is what survives the flag; a bare `extern` does not.
                @test "annotated_public" in csyms
                @test !("bare_extern_public" in csyms)
                @test "__rb_fix_bare_extern_public" in csyms
                @test "__rb_fix_uses_helper" in csyms
            end

            @testset "R2 — healthy library passes" begin
                md = write_metadata(dir, ["annotated_public", "bare_extern_public",
                                          "uses_helper"])
                @test C.verify_wrap_surface(cfg, healthy, md) === nothing
            end

            @testset "R2 — unreachable public API is refused" begin
                collapsed = build_fixture(dir; hidden=true, promote=true)
                md = write_metadata(dir, ["annotated_public", "bare_extern_public",
                                          "uses_helper"])
                err = try
                    C.verify_wrap_surface(cfg, collapsed, md); nothing
                catch e; e end
                @test err isa ErrorException
                msg = sprint(showerror, err)
                @test occursin("NOT reachable", msg)
                # Names the offenders, and does NOT name the one that is fine.
                @test occursin("bare_extern_public", msg)
                @test occursin("uses_helper", msg)
                @test !occursin("→ annotated_public", msg)
                # Points at both halves of the cause.
                @test occursin("visibility", msg)
                @test occursin("promote_statics", msg)
            end

            @testset "R1 — empty surface is refused" begin
                collapsed = build_fixture(dir; hidden=true, promote=true)
                md = write_metadata(dir, String[])
                err = try
                    C.verify_wrap_surface(cfg, collapsed, md); nothing
                catch e; e end
                @test err isa ErrorException
                @test occursin("EMPTY", sprint(showerror, err))
            end

            # A templates-only package (`[types] templates`, no source of its
            # own) has no `functions`: its surface is the STL method table the
            # C++ generator binds as container factories. Since the templates
            # TU's own `replibuild_force::` helpers are filtered out of
            # `functions` (2026-11-13), the table is what stands for the
            # surface, and only a table with no member at all is the empty
            # surface again.
            @testset "R1 — a templates-only surface is its STL table" begin
                collapsed = build_fixture(dir; hidden=true, promote=true)
                bound = Dict{String,Any}("std::vector<int>" => [Dict(
                    "method" => "size", "symbol" => "_ZNKSt6vectorIiSaIiEE4sizeEv")])
                md = write_metadata(dir, String[]; stl = bound)
                @test C.verify_wrap_surface(cfg, collapsed, md) === nothing
                # Every entry empty (a table of gaps) is no surface.
                md = write_metadata(dir, String[];
                                    stl = Dict{String,Any}("std::vector<int>" => Any[]))
                err = try
                    C.verify_wrap_surface(cfg, collapsed, md); nothing
                catch e; e end
                @test err isa ErrorException
                @test occursin("EMPTY", sprint(showerror, err))
            end

            # A graph library that exports constants and no function (Abseil's
            # log_internal_nullguard): its globals are its surface, and the
            # build goes on to wrap their accessors. A single library's empty
            # function list stays the R1 error, globals or not: there it is
            # what `-fvisibility=hidden` leaves of an API. A graph library
            # whose globals the dynamic table does not have is refused too.
            @testset "R1 — a graph library's surface may be its globals" begin
                data_c = joinpath(dir, "data.c")
                write(data_c, "const int kAnswer = 42;\nconst int kTable[3] = {40, 1, 1};\n" *
                              "__attribute__((visibility(\"hidden\"))) const int kHidden = 7;\n")
                data_ll = joinpath(dir, "data.ll")
                data_so = joinpath(dir, "libdata.so")
                (_, rc) = C._clang_for_c_bucket("clang", ["-S", "-emit-llvm", "-g", "-O2", "-fPIC", "-o", data_ll, data_c])
                (_, rc2) = rc == 0 ? C._clang_for_c_bucket("clang", ["-shared", "-fPIC", "-o", data_so, data_ll]) : (nothing, 1)
                @test rc2 == 0 && isfile(data_so)
                if isfile(data_so)
                    syms = dynsym(data_so)
                    @test "kAnswer" in syms && "kTable" in syms && !("kHidden" in syms)
                    g(names...) = Dict{String,Any}(n => Dict{String,Any}("name" => n) for n in names)
                    function data_md(globals)
                        path = joinpath(dir, "compilation_metadata.json")
                        open(io -> JSON.print(io, Dict("functions" => Any[], "globals" => globals)), path, "w")
                        return path
                    end
                    gdir = joinpath(dir, "graph")
                    mkpath(gdir)
                    write(joinpath(gdir, "replibuild.toml"), "[project]\nname = \"wsgraph\"\nroot = \".\"\n\n[graph]\n")
                    gcfg = CM.load_config(joinpath(gdir, "replibuild.toml"))
                    @test gcfg.graph !== nothing
                    @test C.verify_wrap_surface(gcfg, data_so, data_md(g("kAnswer", "kTable", "kHidden"))) === nothing
                    for (c, md) in ((cfg, data_md(g("kAnswer", "kTable"))),       # a single library
                                    (gcfg, data_md(g("kHidden"))))                # nothing exported
                        err = try
                            C.verify_wrap_surface(c, data_so, md); nothing
                        catch e; e end
                        @test err isa ErrorException && occursin("EMPTY", sprint(showerror, err))
                    end
                end
            end

            @testset "must not fire" begin
                md = write_metadata(dir, ["annotated_public"])
                # An executable is not wrapped; the guard has no opinion.
                @test C.verify_wrap_surface(fixture_config(dir; binary_type=:executable),
                                            healthy, md) === nothing
                # Unaskable questions assert nothing rather than failing.
                @test C.verify_wrap_surface(cfg, healthy, nothing) === nothing
                @test C.verify_wrap_surface(cfg, healthy,
                                            joinpath(dir, "absent.json")) === nothing
                @test C.verify_wrap_surface(cfg, joinpath(dir, "absent.so"), md) === nothing
            end

            # R1 used to require `promoted_count > 0`, and this file asserted the
            # complement: "metadata with no functions and no promoted symbols is
            # not a collapse". That exemption was the hole. `-fvisibility=hidden`
            # with `promote_statics` OFF hides an API without renaming anything,
            # so promoted_count is 0 — and llamacpp went through on exactly that
            # path, linking 101 MB with its whole API hidden (GGML_API is a bare
            # `extern` unless GGML_SHARED is defined) and wrapping zero functions
            # at exit code 0.
            #
            # The contract is now the empty surface itself, whatever caused it: a
            # library that exports symbols but yields no wrappable function cannot
            # produce a usable wrapper, and saying so at build time is the whole
            # point of this guard.
            @testset "R1 — empty surface is refused without promotion too" begin
                plain = build_fixture(dir; hidden=false, promote=false)
                if plain !== nothing
                    err = try
                        C.verify_wrap_surface(cfg, plain, write_metadata(dir, String[])); nothing
                    catch e; e end
                    @test err isa ErrorException
                    msg = sprint(showerror, err)
                    @test occursin("EMPTY", msg)
                    # Advice must match the cause: nothing was renamed here, so the
                    # promotion fix would be a wrong lead.
                    @test !occursin("promote_statics = false", msg)
                    @test occursin("_SHARED", msg) || occursin("inert", msg)
                end
            end
        end
    end
end
