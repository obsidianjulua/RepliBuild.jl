# test_jlcs_artifact_live.jl — the prebuilt libJLCS, loaded and run.
#
# Two prebuilt sources, one build: the `JLCS` artifact, a release of this
# repository, and a JLCS_jll the environment has installed (it is not a
# dependency). Both are a libJLCS with LLVM and MLIR linked in
# (deps/jlcs_jll/build_tarballs.jl, and its Yggdrasil copy). This runs the
# dialect through each in a child with REPLIBUILD_JLCS set to it, whatever
# local build is beside it: the library must come from that source, load with
# every symbol resolved, depend on no LLVM or MLIR library, and parse, lower
# and JIT a module.
#
# A source is skipped where it has no library for the host or it cannot be
# fetched (offline, or a release not yet published). The JLL is skipped also
# where the environment has none, which is CI, or one of another dialect or
# older than this checkout's own JLCS_VERSION.

using Test
using RepliBuild

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

haskey(ENV, "REPLIBUILD_HOME") || (ENV["REPLIBUILD_HOME"] = mktempdir())

const _JAL_SOURCES = (
    (:jll, "JLCS_jll", RepliBuild.JLCSLibrary.jll_location(; install = true)),
    (:artifact, "JLCS artifact", RepliBuild.JLCSLibrary.artifact_location(; install = true)),
)

for (source, what, loc) in _JAL_SOURCES
    if loc.source !== source
        @testset "prebuilt libJLCS, live: $what" begin
            @info "skipped: no prebuilt libJLCS from $what here" reason = loc.note
            @test_skip false
        end
        continue
    end
    @testset "prebuilt libJLCS, live: $what" begin
        code = """
        using RepliBuild, Libdl
        M = RepliBuild.MLIRNative
        loc = RepliBuild.JLCSLibrary.locate()
        println("PROBE source: ", loc.source === $(repr(source)) ? "PASS" : "FAIL \$(loc.source)")
        p = M.libJLCS_path()
        println("PROBE path: ", p == $(repr(loc.path)) ? "PASS" : "FAIL \$p")
        h = Libdl.dlopen(p, Libdl.RTLD_NOW | Libdl.RTLD_LOCAL; throw_error = false)
        println("PROBE rtld_now: ", h === nothing ? "FAIL does not load" : "PASS")
        J = RepliBuild.JLCSLibrary
        v = J.library_abi_version(p)
        println("PROBE abi: ", v == J.ABI_VERSION ? "PASS" : "FAIL library \$v, RepliBuild \$(J.ABI_VERSION)")
        ok = try
            redirect_stdout(devnull) do
                M.test_dialect()
            end
            true
        catch e
            println("test_dialect threw: ", sprint(showerror, e))
            false
        end
        println("PROBE dialect: ", ok ? "PASS" : "FAIL")
        sum = Ref{Int32}(0)
        rc = ccall((:jlcs_selftest_jit_add, M.libJLCS), Cint, (Int32, Int32, Ptr{Int32}), 40, 2, sum)
        println("PROBE selftest: ", (rc == 0 && sum[] == 42) ? "PASS" : "FAIL rc=\$rc sum=\$(sum[])")
        loaded = filter(l -> occursin(r"lib(LLVM|MLIR)[-.]", basename(l)) && !occursin("julia", l), Libdl.dllist())
        println("PROBE no_system_llvm: ", isempty(loaded) ? "PASS" : "FAIL \$loaded")
        # One libJLCS in the process, and the JLL's module never loaded: its
        # `__init__` would open a copy of its own.
        jlcs = unique(realpath.(filter(l -> occursin(r"^libJLCS\\.", basename(l)), Libdl.dllist())))
        println("PROBE one_libjlcs: ", length(jlcs) == 1 ? "PASS" : "FAIL \$jlcs")
        println("PROBE jll_module: ", haskey(Base.loaded_modules, J.JLL) ? "FAIL loaded" : "PASS")
        println("PROBE_DONE")
        """
        r = withenv("REPLIBUILD_JLCS" => String(source)) do
            run_isolated(`-e $code`; timeout = 300)
        end
        v = probe_verdicts(r.output)
        @test r.ok
        @test haskey(v, "PROBE_DONE")
        for name in ("source", "path", "rtld_now", "abi", "dialect", "selftest", "no_system_llvm",
                     "one_libjlcs", "jll_module")
            @test startswith(get(v, name, "no PROBE line"), "PASS")
        end
    end
end
