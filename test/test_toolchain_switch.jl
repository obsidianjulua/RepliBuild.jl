# Switching toolchains: what a build depends on.
#
# A C project's compiler is the JLL clang pinned to Julia's own libLLVM. Julia
# 1.12 is LLVM 18 and 1.13 is LLVM 20, and the project hash had no toolchain in
# it, so a switch rebuilt only because `Base.hash` happens to differ between
# 1.12 and 1.13 (it is not stable across Julia releases, so it is not a cache
# key either).
#
# Toolchain-free.

using Test
using RepliBuild

const _TS_C  = RepliBuild.Compiler
const _TS_CM = RepliBuild.ConfigurationManager

_ts_path(p) = replace(p, '\\' => '/')

function _ts_project(dir, language)
    mkpath(joinpath(dir, "src"))
    write(joinpath(dir, "src", "main.c"), "int f(void) { return 0; }\n")
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "probe"
    root = "$(_ts_path(dir))"

    [compile]
    source_files = ["$(_ts_path(joinpath(dir, "src", "main.c")))"]

    [cache]
    enabled = true
    directory = ".replibuild_cache"

    [wrap]
    language = "$language"
    """)
    return _TS_CM.load_config(joinpath(dir, "replibuild.toml"))
end

_is_sha256_hex(s) = length(s) == 64 && all(c -> c in "0123456789abcdef", s)

@testset "Toolchain switching" begin

    @testset "the toolchain identity names the compiler a project uses" begin
        mktempdir() do d
            c   = _ts_project(joinpath(d, "c"), "c")
            cpp = _ts_project(joinpath(d, "cpp"), "cpp")
            # C: Julia's own libLLVM, which the JLL clang is pinned to.
            @test startswith(_TS_C._toolchain_identity(c), "libllvm $(Base.libllvm_version) | ")
            # C++: the system clang. Julia's libLLVM plays no part, so a Julia
            # switch must not rebuild a C++ project.
            @test startswith(_TS_C._toolchain_identity(cpp), "system ")
            @test !occursin("libllvm", _TS_C._toolchain_identity(cpp))
        end
    end

    @testset "the project hash moves with the toolchain, and only with it" begin
        mktempdir() do d
            cfg = _ts_project(d, "c")
            a = _TS_C.compute_project_hash(cfg; toolchain="libllvm 18.1.7 | x")
            b = _TS_C.compute_project_hash(cfg; toolchain="libllvm 20.1.8 | x")
            @test a != b
            @test _TS_C.compute_project_hash(cfg; toolchain="libllvm 18.1.7 | x") == a
            # A build takes the identity itself.
            @test _TS_C.compute_project_hash(cfg) ==
                  _TS_C.compute_project_hash(cfg; toolchain=_TS_C._toolchain_identity(cfg))
            # SHA-256, not Base.hash: the key is written to disk and read back
            # by whatever Julia runs next.
            @test _is_sha256_hex(a)
        end
    end

    @testset "the per-file IR fingerprint carries the same identity" begin
        mktempdir() do d
            cfg = _ts_project(d, "c")
            a = _TS_C.compute_compile_fingerprint(cfg; toolchain="libllvm 18.1.7 | x")
            @test a != _TS_C.compute_compile_fingerprint(cfg; toolchain="libllvm 20.1.8 | x")
            @test _TS_C.compute_compile_fingerprint(cfg) ==
                  _TS_C.compute_compile_fingerprint(cfg; toolchain=_TS_C._toolchain_identity(cfg))
            @test _is_sha256_hex(a)
        end
    end
end
