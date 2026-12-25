# PrecompileWorkload.jl — compile the wrapper-load path once, when the package
# is precompiled, instead of in every process that loads a wrapper.
#
# Loading a C++ wrapper runs `JITManager.initialize_global_jit`: it reads the
# library's metadata, generates the thunk module's text and hands it to
# libJLCS. The Julia half of that (the JSON read, `JLCSIRGenerator`, the checks
# on the generated text) was compiled from nothing in each process: about 9 s
# on Julia 1.13 and 3 s on 1.14 before the first call could be made
# (2026-12-19), in every test child and every user session.
#
# The workload runs that half on vendored metadata (`src/precompile/`: the
# metadata and thunk manifest of a fixture library, paths scrubbed), so the
# compiled code lands in the package's cache. It needs no libJLCS, compiler or
# library, so it runs wherever the package precompiles. The half that calls
# libJLCS cannot run here and is compiled without being run (`precompile`).
#
# It must never fail a precompile: vendored metadata can fall behind the
# generator, and then the only loss is this file's benefit.

const _WORKLOAD_DIR = joinpath(@__DIR__, "precompile")
const _WORKLOAD_SETS = ("stress",)

for set in _WORKLOAD_SETS, kind in ("metadata", "manifest")
    include_dependency(joinpath(_WORKLOAD_DIR, "$(set).$(kind).json"))
end

"""
    _wrapper_load_workload(dir = _WORKLOAD_DIR) -> Int

Run the Julia half of a wrapper's load on each vendored metadata set and
return the number of characters of thunk module text generated (0 means the
workload did nothing).
"""
function _wrapper_load_workload(dir::String = _WORKLOAD_DIR)
    written = 0
    for set in _WORKLOAD_SETS
        metadata = _read_json(joinpath(dir, set * ".metadata.json"))
        manifest = _read_json(joinpath(dir, set * ".manifest.json"))
        needed = Set{String}(get(manifest, "function_thunks", String[]))
        JLCSIRGenerator.apply_type_imports!(metadata, dir)
        callees = JITManager._module_callees(metadata, needed)
        (bound, _) = JITManager._preflight_callees(n -> nothing, callees, callees)
        vtables = DWARFParser.VtableInfo(Dict{String, DWARFParser.ClassInfo}(),
                                         Dict{String, UInt64}(), Dict{String, UInt64}())
        ir = JLCSIRGenerator.generate_jlcs_ir(vtables, metadata; needed_symbols = needed)
        JITManager._assert_callees_declared(ir, set)
        JITManager._assert_symbols_unique(ir, set)
        JITManager._check_module_declarations(ir, callees, bound, set)
        written += length(ir)
    end
    return written
end

import PrecompileTools
PrecompileTools.@setup_workload begin
    PrecompileTools.@compile_workload begin
        try
            Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
                _wrapper_load_workload()
            end
        catch
        end
    end
end
precompile(JITManager.initialize_global_jit, (String,))
# The same for a wrapper whose thunks `wrap` compiled: opening their library.
precompile(JITManager.open_thunks_library, (String,))
