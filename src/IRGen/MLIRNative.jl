#!/usr/bin/env julia
# MLIRNative.jl - Julia bindings to JLCS MLIR Dialect
#
# Low-level ccall interface to MLIR C API and custom JLCS dialect
# Part of RepliBuild.jl toolchain for advanced FFI code generation

module MLIRNative

export create_context, create_module, destroy_context, parse_module, clone_module
export get_module_operation, print_module
export get_function_op, get_function_type, get_num_inputs, get_input_type
export is_integer, get_integer_width, is_f32, is_f64
export lower_to_llvm
export create_jit, destroy_jit, register_symbol, register_symbol_global, lookup
export jit_invoke, invoke_safe
export emit_llvmir, emit_object
export check_library, test_dialect
export has_pending_exception, get_pending_exception, clear_pending_exception
export take_pending_exception, exception_type, exception_pointer, release_exception
export take_diagnostics

# =============================================================================
# MLIR C API Bindings
# =============================================================================

# Library paths
# Note: We use libJLCS for C API functions since it includes wrappers
# that link against the static MLIRCAPIIR library
import ..SRC_DIR
import ..EnvironmentDoctor
import SHA
import Libdl

# `Libdl.dlext` rather than a literal "so". CMake names this target by the host
# convention, and on mingw that is `libJLCS.dll` — the `lib` prefix is kept, only
# the extension changes — so a hardcoded ".so" pointed at a file that the build
# had just successfully produced under a different name.
#
# Where the library is (a local build, `JLCS_jll`, or the `JLCS` artifact) is
# decided when it is first opened, by `JLCSLibrary`: `libJLCS` is what `ccall`
# names, and `libJLCS_path()` is the same answer as a path, for everything that
# links against the file, opens it by hand or asks whether it exists.
import ..JLCSLibrary
const libJLCS = Libdl.LazyLibrary(Libdl.LazyLibraryPath(JLCSLibrary.LoadPath()))

"""
    libJLCS_path(; install = true) -> String

The path of the dialect library. When there is none, the local build's path,
so an `isfile` on the result is the question "is there a libJLCS". With
`install = false` a prebuilt library that is not on disk yet is not downloaded.
"""
libJLCS_path(; install::Bool = true)::String = JLCSLibrary.path(; install)

"""
    CXX_PERSONALITY

Name of the C++ exception personality routine on this host.

Itanium-ABI unwinding is DWARF-based and calls `__gxx_personality_v0`. mingw-w64
on x86-64 unwinds with SEH and calls `__gxx_personality_seh0` — and that is not
a spelling preference: the C++ runtime there exports only the latter, so IR
naming v0 fails to link with exactly one undefined symbol, a diagnostic that
mentions neither exceptions nor Windows.

This MUST agree with `kCxxPersonality` in `src/mlir/impl/JLCSPasses.cpp`, the
same fact on the dialect's C++ side. Both key on the host because the dialect
feeds an in-process JIT and the AOT thunks built beside it, so the target is
always the host.
"""
const CXX_PERSONALITY = Sys.iswindows() ? "__gxx_personality_seh0" :
                                          "__gxx_personality_v0"

# Check if JLCS library exists
function check_library()
    loc = JLCSLibrary.locate()
    if loc.source === :missing
        error("""
        JLCS dialect library not found at: $(loc.path)$(isempty(loc.note) ? "" : "\n        (" * loc.note * ")")

        $(join(EnvironmentDoctor.jlcs_build_advice(), "\n"))

        It needs a system LLVM/MLIR $(EnvironmentDoctor.MIN_LLVM_VERSION)+ from one install. RepliBuild.check_environment()
        checks the toolchain; the manual's Install page ("The JLCS dialect") has the steps.
        """)
    end
    # There, and this RepliBuild's dialect: a library from another release
    # would be called with IR and arguments it does not expect.
    JLCSLibrary.verify_abi!(loc)
end

# MLIR C API opaque types
const MlirContext = Ptr{Cvoid}
const MlirModule = Ptr{Cvoid}
const MlirOperation = Ptr{Cvoid}
const MlirLocation = Ptr{Cvoid}
const MlirStringRef = Ptr{Cvoid}
const MlirExecutionEngine = Ptr{Cvoid}
const MlirType = Ptr{Cvoid}

# =============================================================================
# Context Management
# =============================================================================

"""
    create_context() -> MlirContext

Create a new MLIR context and register the JLCS dialect.

The context must be destroyed with `destroy_context()` when done.
"""
function create_context()
    check_library()

    # Create MLIR context (using C API wrapper in libJLCS)
    ctx = ccall((:mlirContextCreate, libJLCS), MlirContext, ())

    if ctx == C_NULL
        error("Failed to create MLIR context")
    end

    # Register JLCS dialect with context
    ccall((:registerJLCSDialect, libJLCS), Cvoid, (MlirContext,), ctx)

    return ctx
end

"""
    destroy_context(ctx::MlirContext)

Destroy an MLIR context and free its resources.
"""
function destroy_context(ctx::MlirContext)
    ccall((:mlirContextDestroy, libJLCS), Cvoid, (MlirContext,), ctx)
end

# =============================================================================
# Module Management
# =============================================================================

"""
    create_module(ctx::MlirContext, location::MlirLocation) -> MlirModule

Create an empty MLIR module in the given context.
"""
function create_module(ctx::MlirContext, location::MlirLocation)
    return ccall((:mlirModuleCreateEmpty, libJLCS), MlirModule, (MlirLocation,), location)
end

"""
    create_module(ctx::MlirContext) -> MlirModule

Create an empty MLIR module with unknown location.
"""
function create_module(ctx::MlirContext)
    # Get unknown location
    loc = ccall((:mlirLocationUnknownGet, libJLCS), MlirLocation, (MlirContext,), ctx)
    return create_module(ctx, loc)
end

"""
    jit_source_path(source::String; base::AbstractString="") -> String

Stable on-disk path for a parsed MLIR module, keyed on the module text itself.

The parser stamps every op with a `FileLineColLoc` naming the buffer it came
from, and `createDIScopeForLLVMFuncOpPass` turns that into the `DIFile` of the
emitted DWARF. So whatever name the buffer carries is the filename gdb asks for
when you break inside a JIT'd thunk. Naming it after a real file that exists on
disk is what turns "`-`: No such file or directory" into stepping the generated
MLIR.

`base` is the library's `.debug` directory, so the sources sit beside the
wrapper they belong to and travel with a vendored one. **A wrapper installed
read-only cannot be written to**, so an unwritable `base` silently falls back to
a shared temp directory: losing co-location costs nothing, losing the source
view costs the whole feature.

Keyed on a content hash so re-running the same build reuses one path instead of
accumulating a file per run — which is the failure mode `~/.debug/jit`
demonstrated at 718 directories.
"""
function jit_source_path(source::String; base::AbstractString="")
    digest = bytes2hex(SHA.sha256(source))[1:16]
    fname = "jlcs_$(digest).mlir"
    if !isempty(base)
        dir = joinpath(base, "mlir")
        # Probe rather than predict: read-only depots, odd permissions and
        # missing parents all present differently, and all mean the same thing.
        try
            mkpath(dir)
            return joinpath(dir, fname)
        catch
        end
    end
    return joinpath(tempdir(), "replibuild_jit", fname)
end

"""
    debug_dir_for(binary_path::AbstractString) -> String

The `.debug` directory belonging to a wrapped library.

Anchored on the wrapper directory holding the `.so` (`<pkg>/julia/lib*.so`), so
this lands at `<pkg>/.debug` — a sibling of `build/`, `julia/` and
`.replibuild_cache/`, and removed by [`RepliBuild.clean`](@ref) with them.
"""
debug_dir_for(binary_path::AbstractString) =
    joinpath(dirname(dirname(abspath(binary_path))), ".debug")

"""
    parse_module(ctx, source; source_name="", debug_base="") -> MlirModule

Parse an MLIR module from a string.

`source_name` names the buffer for debug info; when omitted it defaults to
[`jit_source_path`](@ref) under `debug_base` (the owning library's `.debug`
directory) and the text is written there if not already present, so a JIT'd
thunk is steppable in gdb. Writing is best-effort — a failure costs the source
view and nothing else, so it must never take the parse down with it.
"""
function parse_module(ctx::MlirContext, source::String;
                      source_name::String="", debug_base::AbstractString="")
    name = if !isempty(source_name)
        source_name
    else
        p = jit_source_path(source; base=debug_base)
        try
            # Content-keyed, so an existing file is already this exact text.
            if !isfile(p)
                mkpath(dirname(p))
                write(p, source)
            end
            p
        catch
            ""   # unnamed parse: DWARF still emitted, just no openable source
        end
    end
    mod = ccall((:jlcsModuleCreateParse, libJLCS), MlirModule,
                (MlirContext, Cstring, Cstring), ctx, source, name)
    if mod == C_NULL
        # The diagnostic below carries a loc() naming the buffer, which for a
        # named parse is a real file that is still on disk. This copy is the
        # fallback for the unnamed case, where the loc says "-" and the text
        # would otherwise be gone: same coordinates, somewhere openable.
        dump_path = joinpath(tempdir(), "replibuild_bad_module.mlir")
        hint = try
            write(dump_path, source)
            "A copy of the module text is at:\n  $dump_path\n" *
            "(If the loc() below says \"-\", its LINE:COL index THAT file.)"
        catch
            "Module text could not be written to $dump_path."
        end
        error(_with_diagnostics(
            "Failed to parse MLIR module ($(count(==('\n'), source) + 1) lines).\n$hint"))
    end
    return mod
end

"""
    clone_module(mod::MlirModule) -> MlirModule

Clone an MLIR module.
"""
function clone_module(mod::MlirModule)
    return ccall((:jlcs_module_clone, libJLCS), MlirModule, (MlirModule,), mod)
end

"""
    get_module_operation(mlir_module::MlirModule) -> MlirOperation

Get the operation backing a module.
"""
function get_module_operation(mlir_module::MlirModule)
    return ccall((:mlirModuleGetOperation, libJLCS), MlirOperation, (MlirModule,), mlir_module)
end

"""
    print_module(mlir_module::MlirModule)

Print an MLIR module to stdout.
"""
function print_module(mlir_module::MlirModule)
    op = get_module_operation(mlir_module)
    ccall((:mlirOperationDump, libJLCS), Cvoid, (MlirOperation,), op)
end

# =============================================================================
# Introspection
# =============================================================================

function get_function_op(mod::MlirModule, name::String)
    return ccall((:jlcs_module_get_function, libJLCS), MlirOperation, (MlirModule, Cstring), mod, name)
end

function get_function_type(op::MlirOperation)
    return ccall((:jlcs_function_get_type, libJLCS), MlirType, (MlirOperation,), op)
end

function get_num_inputs(type::MlirType)
    return ccall((:jlcs_function_type_get_num_inputs, libJLCS), Int, (MlirType,), type)
end

function get_input_type(type::MlirType, index::Int)
    return ccall((:jlcs_function_type_get_input, libJLCS), MlirType, (MlirType, Int), type, index)
end

function is_integer(type::MlirType)
    return ccall((:jlcs_type_is_integer, libJLCS), Bool, (MlirType,), type)
end

function get_integer_width(type::MlirType)
    return ccall((:jlcs_integer_type_get_width, libJLCS), Int, (MlirType,), type)
end

function is_f32(type::MlirType)
    return ccall((:jlcs_type_is_f32, libJLCS), Bool, (MlirType,), type)
end

function is_f64(type::MlirType)
    return ccall((:jlcs_type_is_f64, libJLCS), Bool, (MlirType,), type)
end

# =============================================================================
# Transformations
# =============================================================================

"""
    take_diagnostics() -> String

Whatever MLIR said during the most recent fallible call on this thread, and
clear it. `""` when it said nothing, which is the normal case.

MLIR reports failures through its DiagnosticEngine — the offending op, the type
that will not translate, and a `FileLineColLoc`. With no handler registered all
of that went to stderr and Julia raised a generic message, so a wrapper that
failed to load explained itself to a stream nobody was reading.

The locations are why this is captured rather than merely silenced: a parse is
named after the content-keyed `.mlir` [`jit_source_path`](@ref) already wrote,
so the file and line in the error text are the ones gdb opens when you break in
the resulting thunk.
"""
function take_diagnostics()
    ptr = ccall((:jlcs_get_diagnostics, libJLCS), Cstring, ())
    msg = ptr == C_NULL ? "" : unsafe_string(ptr)   # copies before the next call clears it
    ccall((:jlcs_clear_diagnostics, libJLCS), Cvoid, ())
    return msg
end

# Appends MLIR's own account of a failure to `msg`, when it had one.
function _with_diagnostics(msg::AbstractString)
    diag = try
        take_diagnostics()
    catch
        ""      # an older libJLCS without the symbol must not mask the real error
    end
    return isempty(strip(diag)) ? String(msg) : "$msg\n\nMLIR reported:\n$diag"
end

"""
    lower_to_llvm(module::MlirModule) -> Bool

Run standard lowering passes (Func -> LLVM, Arith -> LLVM) on the module.
Returns true on success.

Still returns Bool rather than throwing: callers branch on it, and one of them
degrades to Tier-2-disabled rather than failing the load. They compose the
error, so [`_with_diagnostics`](@ref) is theirs to call.
"""
function lower_to_llvm(mod::MlirModule)
    return ccall((:jlcs_lower_to_llvm, libJLCS), Bool, (MlirModule,), mod)
end

# =============================================================================
# C++ Exception Buffer API
# =============================================================================

"""
    has_pending_exception() -> Bool

Check if a C++ exception was caught by a jlcs.try_call thunk.
"""
@inline function has_pending_exception()::Bool
    return ccall((:jlcs_has_pending_exception, libJLCS), Bool, ())
end

"""
    get_pending_exception() -> String

Get the message from the last caught C++ exception.
"""
function get_pending_exception()::String
    cstr = ccall((:jlcs_get_pending_exception, libJLCS), Cstring, ())
    return unsafe_string(cstr)
end

"""
    clear_pending_exception()

Clear the pending C++ exception state.
"""
function clear_pending_exception()
    ccall((:jlcs_clear_pending_exception, libJLCS), Cvoid, ())
end

"""
    take_pending_exception() -> Ptr{Cvoid}

The exception the last thunk caught on this thread, kept alive: an opaque
handle that is the caller's to release (`release_exception`), or `C_NULL` when
none is kept. The message stays pending until it is cleared.
"""
take_pending_exception()::Ptr{Cvoid} = ccall((:jlcs_take_pending_exception, libJLCS), Ptr{Cvoid}, ())

"The class of a taken exception as C++ writes it (`\"int\"` for a thrown `int`), or `\"\"` when the C++ runtime did not say."
exception_type(handle::Ptr{Cvoid})::String =
    unsafe_string(ccall((:jlcs_exception_type, libJLCS), Cstring, (Ptr{Cvoid},), handle))

"The address of a taken exception's `std::exception_ptr`, valid until `release_exception`."
exception_pointer(handle::Ptr{Cvoid})::Ptr{Cvoid} =
    ccall((:jlcs_exception_ptr, libJLCS), Ptr{Cvoid}, (Ptr{Cvoid},), handle)

"Let go of a taken exception: C++ destroys the object when nothing else holds it."
release_exception(handle::Ptr{Cvoid}) = ccall((:jlcs_release_exception, libJLCS), Cvoid, (Ptr{Cvoid},), handle)

# =============================================================================
# JIT Execution Engine
# =============================================================================

"""
    create_jit(module::MlirModule; opt_level=2, dump_object=false, shared_libs=String[]) -> MlirExecutionEngine

Create a JIT execution engine for the module.
Automatically attaches host data layout.
Pass `shared_libs` to register shared libraries for symbol resolution (e.g., the C++ library
whose functions are called by JIT thunks).

`dump_object` enables the engine's object cache, which is the **precondition**
for [`dump_object_file`](@ref) — MLIR only retains the emitted object if the
cache exists when the engine is created, and it cannot be enabled afterwards.
Costs the memory to hold every emitted object for the engine's lifetime, so it
is off unless something asked for it.
"""
function create_jit(mod::MlirModule; opt_level::Int=2, dump_object::Bool=false, shared_libs::Vector{String}=String[])
    if isempty(shared_libs)
        jit = ccall((:jlcs_create_jit, libJLCS), MlirExecutionEngine,
                    (MlirModule, Cint, Bool), mod, opt_level, dump_object)
    else
        lib_ptrs = [Base.unsafe_convert(Cstring, s) for s in shared_libs]
        GC.@preserve shared_libs lib_ptrs begin
            jit = ccall((:jlcs_create_jit_with_libs, libJLCS), MlirExecutionEngine,
                        (MlirModule, Cint, Bool, Ptr{Cstring}, Cint),
                        mod, opt_level, dump_object, lib_ptrs, length(lib_ptrs))
        end
    end
    if jit == C_NULL
        # Covers both ways this returns null: the pre-flight type check refusing
        # the module, and ExecutionEngine::create failing. Each writes its reason
        # into the same buffer, so the caller does not have to know which.
        error(_with_diagnostics("Failed to create JIT execution engine."))
    end
    return jit
end

"""
    dump_object_file(jit::MlirExecutionEngine, path::AbstractString) -> String

Write the JIT's emitted object file to `path` and return it.

This is the static counterpart to breaking on a thunk in gdb: the object carries
the same DWARF the JIT registers, so `objdump -dS` interleaves the generated
MLIR with the machine code without a live process, a resolved breakpoint, or a
debugger at all.

Requires the engine to have been created with `dump_object=true`. Throws when
the object was not written — MLIR reports a disabled cache by printing to stderr
and returning normally, which is indistinguishable from success at the call site
and is precisely where a wrapper's diagnostics get lost.
"""
function dump_object_file(jit::MlirExecutionEngine, path::AbstractString)
    mkpath(dirname(abspath(path)))
    ok = ccall((:jlcs_dump_object, libJLCS), Bool,
               (MlirExecutionEngine, Cstring), jit, String(path))
    ok || error("""
        Failed to write the JIT object to $path.
        The engine must be created with `create_jit(...; dump_object=true)` —
        MLIR's object cache cannot be enabled after the fact. Set
        REPLIBUILD_JIT_OBJDUMP=1 before the wrapper is loaded to have
        initialize_global_jit do it for you.""")
    return String(path)
end

"""
    destroy_jit(jit::MlirExecutionEngine)

Destroy the JIT execution engine.
"""
function destroy_jit(jit::MlirExecutionEngine)
    ccall((:jlcs_destroy_jit, libJLCS), Cvoid, (MlirExecutionEngine,), jit)
end

"""
    register_symbol(jit, name, addr)

Make `addr` resolvable as `name` **on this engine only**. Call it before
invoking JIT functions that rely on the symbol.

Prefer this to [`register_symbol_global`](@ref) whenever an engine exists. The
global table is shared by every engine in the process, so two wrappers defining
the same mangled name — two libraries vendoring the same C++ class, or one
library reached by two paths — quietly share one slot and the last registration
wins, sending the loser's thunks into the other library.

This took an engine and ignored it until 2026-08-22: both functions called one C
entry point that always registered globally, so the isolation this signature
implies did not exist.
"""
function register_symbol(jit::MlirExecutionEngine, name::String, addr::Ptr{Cvoid})
    jit == C_NULL && error(
        "register_symbol needs a live engine; use register_symbol_global " *
        "when there is deliberately no engine yet")
    ccall((:jlcs_jit_register_symbol, libJLCS), Cvoid,
          (MlirExecutionEngine, Cstring, Ptr{Cvoid}), jit, name, addr)
end

"""
    register_symbol_global(name, addr)

Make `addr` resolvable as `name` for **every** engine in this process.

Shared, so it is the wrong tool wherever [`register_symbol`](@ref) will do. It
is the right one in exactly one situation, which is why it exists: ORC resolves
a symbol when it materialises the code referencing it, so anything the engine
must see while `create_jit` runs has to be registered before there is an engine
to attach it to. `initialize_global_jit` registers its `dispatch_` and EH
helpers in that window.
"""
function register_symbol_global(name::String, addr::Ptr{Cvoid})
    ccall((:jlcs_jit_register_symbol, libJLCS), Cvoid,
          (MlirExecutionEngine, Cstring, Ptr{Cvoid}), C_NULL, name, addr)
end

"""
    lookup(jit::MlirExecutionEngine, name::String) -> Ptr{Cvoid}

Lookup a function address in the JIT.
"""
function lookup(jit::MlirExecutionEngine, name::String)
    return ccall((:jlcs_jit_lookup, libJLCS), Ptr{Cvoid}, 
                 (MlirExecutionEngine, Cstring), jit, name
    )
end

"""
    jit_invoke(jit::MlirExecutionEngine, name::String, args::Vector{Any})

Invoke a JIT function with arguments.
Note: Arguments must be pointers to the actual values (double indirection).
"""
function jit_invoke(jit::MlirExecutionEngine, name::String, args::Vector{Ptr{Cvoid}})
    # jlcs_jit_invoke expects void** — pointer(args) borrows the Vector's backing
    # array, which must stay alive for the duration of the ccall.
    GC.@preserve args begin
        return ccall((:jlcs_jit_invoke, libJLCS), Bool,
                     (MlirExecutionEngine, Cstring, Ptr{Ptr{Cvoid}}), jit, name, pointer(args))
    end
end

"""
    invoke_safe(jit::MlirExecutionEngine, mod::MlirModule, name::String, args...)

Safely invoke a JIT function by verifying argument types against the MLIR module
signature. The last positional argument must be a `Ref` for the return value.

Convention: `args = (arg_1, ..., arg_N, ret_buffer::Ref)` where N == number of
formal inputs in the function type.
"""
function invoke_safe(jit::MlirExecutionEngine, mod::MlirModule, name::String, args...)
    # 1. Lookup function operation
    op = get_function_op(mod, name)
    if op == C_NULL
        error("Function '$name' not found in module")
    end

    # 2. Get function type
    ftype = get_function_type(op)
    if ftype == C_NULL
        error("Could not determine type for function '$name'")
    end

    num_inputs = get_num_inputs(ftype)

    # Strict invoke convention: N inputs + 1 return buffer
    if length(args) != num_inputs + 1
        error("invoke_safe expected $(num_inputs) inputs + 1 return buffer, got $(length(args)) arguments")
    end

    ret_buffer = args[end]
    if !(ret_buffer isa Ref)
        error("Last argument must be a Ref for the return value")
    end

    # 3. Verify input types and build the Ref vector in one pass.
    # The Refs must remain rooted until the ccall in jit_invoke completes.
    ref_args = Vector{Any}(undef, num_inputs)
    ptr_args = Vector{Ptr{Cvoid}}(undef, num_inputs + 1)

    for i in 1:num_inputs
        arg_val = args[i]
        expected_type = get_input_type(ftype, i - 1)

        valid = false
        if is_integer(expected_type)
            width = get_integer_width(expected_type)
            if width == 32 && arg_val isa Int32
                valid = true
            elseif width == 64 && arg_val isa Int64
                valid = true
            end
        elseif is_f32(expected_type) && arg_val isa Float32
            valid = true
        elseif is_f64(expected_type) && arg_val isa Float64
            valid = true
        end

        if !valid
            error("Argument mismatch at index $i. Expected MLIR type compatible with provided value: $arg_val")
        end

        r = Ref(arg_val)
        ref_args[i] = r
        ptr_args[i] = Base.unsafe_convert(Ptr{Cvoid}, r)
    end

    ptr_args[end] = Base.unsafe_convert(Ptr{Cvoid}, ret_buffer)

    # ref_args holds the input Refs; ret_buffer is the caller's Ref. Both must
    # outlive the ccall inside jit_invoke.
    return GC.@preserve ref_args ret_buffer jit_invoke(jit, name, ptr_args)
end

# =============================================================================
# Testing and Diagnostics
# =============================================================================

"""
    test_dialect()

Test that the JLCS dialect loads and works correctly.

This creates a context, loads the dialect, and verifies basic functionality.
"""
function test_dialect()
    println("="^70)
    println(" JLCS MLIR Dialect Test")
    println("="^70)

    # Step 1: Check library exists
    print("Checking library... ")
    try
        check_library()
        println("✓")
    catch e
        println("✗")
        rethrow(e)
    end

    # Step 2: Create context
    print("Creating MLIR context... ")
    ctx = create_context()
    println("✓")

    # Step 3: Create module
    print("Creating MLIR module... ")
    mod = create_module(ctx)
    println("✓")

    # Step 4: Print module (should be empty)
    println("\nEmpty module:")
    print_module(mod)

    # Step 5: Create jlcs.type_info operation via parsing
    println("\nTesting parsing of jlcs.type_info...")
    ir = """
    module {
      jlcs.type_info "TestClass", !jlcs.c_struct<"TestClass", [i64], [[0 : i64]], packed = false>, "", ""
    }"""
    
    parsed_mod = parse_module(ctx, ir)
    print_module(parsed_mod)
    println("✓ Parsed successfully")

    # Step 6: Cleanup
    print("\nCleaning up... ")
    destroy_context(ctx)
    println("✓")

    println("\n" * "="^70)
    println(" All tests passed!")
    println("="^70)

    return true
end

# =============================================================================
# REPL Helpers
# =============================================================================

"""
    @with_context(body)

Execute body with an MLIR context, automatically cleaning up afterwards.

Example:
```julia
@with_context begin
    mod = create_module(ctx)
    print_module(mod)
end
```
"""
macro with_context(body)
    quote
        ctx = create_context()
        try
            $(esc(body))
        finally
            destroy_context(ctx)
        end
    end
end

"""
    emit_llvmir(mod::MlirModule, output_path::String) -> Bool

Translate an MLIR module (already lowered to LLVM dialect) to LLVM IR text.
This is the in-process half of AOT compilation; use `emit_object` for the
full .ll → .o pipeline.
"""
function emit_llvmir(mod::MlirModule, output_path::String)
    ccall((:jlcs_emit_llvmir, libJLCS), Bool,
          (MlirModule, Cstring), mod, output_path)
end

"""
    emit_object(mod::MlirModule, output_path::String; opt_level::Int=2) -> Bool

AOT compile an MLIR module to a native object file (`.o`).

Two-step process to avoid Julia/system LLVM version conflicts:
  1. Translate MLIR → LLVM IR text in-process (`jlcs_emit_llvmir`)
  2. Compile .ll → .o out-of-process via `llc`
"""
function emit_object(mod::MlirModule, output_path::String; opt_level::Int=2)
    ll_path = output_path * ".ll"
    try
        if !emit_llvmir(mod, ll_path)
            error("Failed to translate MLIR module to LLVM IR")
        end
        run(`llc -filetype=obj -relocation-model=pic -O$opt_level -o $output_path $ll_path`)
        return true
    finally
        rm(ll_path, force=true)
    end
end

end # module MLIRNative