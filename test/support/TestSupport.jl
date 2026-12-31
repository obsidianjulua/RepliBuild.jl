# test/support/TestSupport.jl — what toolchain tests used to hand-roll: "skip
# when a prerequisite is missing", "run this in a process that may crash or
# hang", and reading a PE image's link times.
#
# Included by the test files themselves, not by the suites, so a file run on its
# own behaves exactly as it does inside devtests:
#
#     isdefined(@__MODULE__, :TestSupport) ||
#         include(joinpath(@__DIR__, "support", "TestSupport.jl"))
#     using .TestSupport
#
# The `isdefined` guard lets every file include it into one suite process
# without replacing the module each time.

module TestSupport

using Test
import Libdl
import RepliBuild

export have, requires, run_isolated, probe_verdicts, restamp_thunks!, pe_link_times, compiler_source, built_output,
       cfunction_examples

const REPO_ROOT = dirname(dirname(@__DIR__))

# ── Prerequisites ────────────────────────────────────────────────────────────

const _TOOLS = Dict(:clang => "clang", :clangxx => "clang++", :cmake => "cmake",
                    :git => "git", :nm => "nm", :cargo => "cargo", :rustc => "rustc",
                    :llvm_cxxfilt => "llvm-cxxfilt")

"""
    have(need::Symbol) -> Bool

`:libJLCS` (the Tier-2 dialect library is built), `:llvm_abi` (that library
loads and has the SysV ABI oracle, which it gets only when built against an LLVM
whose ABI lowering library has the x86-64 classifier: LLVM 23+), `:llvm` (a
system LLVM that `LLVMEnvironment.get_toolchain` finds: BuildBridge starts every
tool it names through it, and the runtests CI runners have none), `:llvm_link`
(the llvm-link a C++ link runs: BuildBridge starts it by bare name on the `PATH`
that `LLVMEnvironment.with_llvm_env` sets, which can reach a bin, such as
apt.llvm.org's `/usr/lib/llvm-N/bin`, that the user's `PATH` does not), or a tool
on `PATH`:
`:clang`, `:clangxx`, `:cmake`, `:git`, `:nm`, `:cargo`, `:rustc`, `:llvm_cxxfilt` (the
system's or the bundled copy, as `Tools` resolves it). An unknown name is an error rather
than `false`, because a misspelt prerequisite would otherwise skip its file
forever and look like a machine without the tool.
"""
function have(need::Symbol)
    need === :libJLCS && return isfile(RepliBuild.MLIRNative.libJLCS_path(; install = false))
    need === :llvm_abi && return have(:libJLCS) && _libjlcs_exports(:jlcs_abi_oracle_sysv)
    need === :llvm && return _system_llvm_found()
    need === :llvm_link && return _system_llvm_found() &&
        RepliBuild.LLVMEnvironment.with_llvm_env(() -> Sys.which("llvm-link") !== nothing)
    haskey(_TOOLS, need) ||
        error("TestSupport.have: unknown prerequisite :$need " *
              "(known: :libJLCS, :llvm_abi, :llvm, :llvm_link, $(join(sort!([":$k" for k in keys(_TOOLS)]), ", ")))")
    name = _TOOLS[need]
    RepliBuild.Tools.known(name) && return RepliBuild.Tools.have(name)
    return Sys.which(name) !== nothing
end

# Whether libJLCS loads and exports `sym`. Optional parts of the library are
# compiled in or left out at build time, and only the export says which.
function _libjlcs_exports(sym::Symbol)
    h = Libdl.dlopen(RepliBuild.MLIRNative.libJLCS_path(); throw_error = false)
    h === nothing && return false
    return Libdl.dlsym(h, sym; throw_error = false) !== nothing
end

# `get_toolchain` raises (`error`, so an ErrorException) when it finds no system
# LLVM; anything else it raises is a bug and propagates.
function _system_llvm_found()
    try
        RepliBuild.LLVMEnvironment.get_toolchain()
        return true
    catch e
        e isa ErrorException || rethrow()
        return false
    end
end

"""
    requires(what, needs::Symbol...) -> Bool

`true` when every prerequisite is present. Otherwise records a skipped testset
named after `what` and the missing prerequisites, and returns `false`.

This replaces `exit(0)`. Inside an `include`, `exit(0)` ends the whole suite with
a success status: every file after it silently never runs and the run still
looks green. Standalone the two are indistinguishable. A file wraps its body in

    if requires("JLCS producers", :libJLCS, :clangxx)
    …
    end # requires

and runtests.jl refuses an include-time `exit` in any file a suite includes.
"""
function requires(what::AbstractString, needs::Symbol...)
    absent = [n for n in needs if !have(n)]
    isempty(absent) && return true
    names = join(string.(absent), ", ")
    @info "Skipping $what — not found: $names"
    @testset "$what (skipped — not found: $names)" begin
        @test_skip false
    end
    return false
end

# ── What a build wrote ───────────────────────────────────────────────────────

"""
    built_output(toml_path) -> String

The directory that holds what the last `build` of this project wrote: the
output directory, or, where that held a wrapper already (an earlier run's, or
an earlier `wrap` of the same file), the set that waits for the next `wrap`
(`OutputSets`). A test that reads the library or its metadata before it wraps
asks this, each time; `julia/` is the wrapped set's until then.
"""
function built_output(toml_path::AbstractString)
    config = RepliBuild.ConfigurationManager.load_config(String(toml_path))
    out = RepliBuild.OutputSets.output_dir(config)
    return RepliBuild.OutputSets.pending(config) ? RepliBuild.OutputSets.next_dir(out) : out
end

# ── Isolated processes ───────────────────────────────────────────────────────

"""
    run_isolated(args::Cmd; timeout=600, project=REPO_ROOT, echo=true)
        -> (; ok, exitcode, signal, timedout, output)

Run `julia --project=<project> <args…>` in a fresh process with stdout and stderr
captured together, and SIGKILL it after `timeout` seconds. `args` is a script and
its arguments, or `-e <code>`.

For anything whose failure mode is a crash or a hang (an ABI break, a JIT
deadlock, a pipe that never drains): the failure takes the child, not the suite.

- SIGKILL, not SIGTERM: a julia wedged in native code ignores SIGTERM.
- Output goes through a file, not a pipe. A chatty child cannot block on a full
  pipe buffer while this process waits for it to exit, which is the deadlock the
  C-bucket clang call had (`test_c_bucket_pipe.jl`).
- On failure the captured output is echoed to stderr, since otherwise it is lost.
  Pass `echo=false` when a non-zero exit is an expected outcome being classified.
"""
function run_isolated(args::Cmd; timeout::Real = 600, project::AbstractString = REPO_ROOT,
                      echo::Bool = true)
    log = tempname()
    cmd = `$(Base.julia_cmd()) --project=$project $args`
    proc = open(log, "w") do io
        run(pipeline(ignorestatus(cmd); stdout = io, stderr = io); wait = false)
    end
    timedout = timedwait(() -> process_exited(proc), float(timeout); pollint = 0.2) === :timed_out
    timedout && kill(proc, Base.SIGKILL)
    wait(proc)
    output = read(log, String)
    rm(log; force = true)
    ok = !timedout && proc.exitcode == 0 && proc.termsignal == 0
    if !ok && echo
        println(stderr, "── isolated run failed (exit=$(proc.exitcode), signal=$(proc.termsignal), ",
                "timed out=$timedout): $cmd\n", output)
    end
    return (; ok, exitcode = proc.exitcode, signal = proc.termsignal, timedout, output)
end

"""
    restamp_thunks!(thunks) -> String

Make the thunks library at `thunks` one linked against another dialect's
libJLCS, as every compiled one on disk is after the dialect's ABI changes: the
soname it imports, `libJLCS.so.<ABI>`, is rewritten in place to that of a
dialect the JIT serves (`JITManager.SERVED_DIALECTS`). Returns the soname it now
needs.
"""
function restamp_thunks!(thunks::AbstractString)
    abi = string(RepliBuild.JLCSLibrary.ABI_VERSION)
    own = "libJLCS.so." * abi
    # A dialect the JIT serves, written in as many digits: the rewrite is in place.
    served = [string(d) for d in RepliBuild.JITManager.SERVED_DIALECTS if ncodeunits(string(d)) == ncodeunits(abi)]
    isempty(served) && error("restamp_thunks!: no dialect in JITManager.SERVED_DIALECTS has as many digits as $abi")
    other = "libJLCS.so." * last(served)
    bytes = read(thunks)
    at = findall(codeunits("\0" * own * "\0"), bytes)
    isempty(at) && error("restamp_thunks!: $thunks does not name $own")
    foreach(r -> bytes[first(r)+1:last(r)-1] = codeunits(other), at)
    # A new file: this process may have the old one open.
    rm(thunks)
    write(thunks, bytes)
    return other
end

"""
    probe_verdicts(output) -> Dict{String,String}

Parse the probe protocol: one `PROBE <name>: <verdict>` line per case, then
`PROBE_DONE` when the script ran to its end. Returns `name => verdict`
(`"PASS …"` or `"FAIL <detail>"`), plus `"PROBE_DONE" => ""`.

Assert with `startswith(get(v, name, "no PROBE line"), "PASS")`, so a failure
prints the probe's own detail instead of a regex miss over the whole output.
"""
function probe_verdicts(output::AbstractString)
    v = Dict{String,String}()
    for line in eachline(IOBuffer(output))
        if line == "PROBE_DONE"
            v["PROBE_DONE"] = ""
            continue
        end
        m = match(r"^PROBE (\S+): (.*)$", line)
        m === nothing || (v[m.captures[1]] = m.captures[2])
    end
    return v
end

"""
    cfunction_examples(text, wrapper = text) -> Vector{Tuple{String,Bool}}

Every `callback = …` line in `text` (a wrapper, or one docstring of it), and
whether a user can paste it: Julia parses it as one assignment of
`@cfunction(f, R, (A, …))`, with a return type and a tuple of argument types, and
every type it names is Base's or bound by the module `wrapper` is the text of.
Assert how many there are, too.
"""
function cfunction_examples(text::AbstractString, wrapper::AbstractString = text)
    bound = keys(RepliBuild.Wrapper._toplevel_names(wrapper))
    named(x) = x isa Symbol ? (string(x) in bound || (isdefined(Base, x) && getglobal(Base, x) isa Type)) :
               x isa Expr ? all(named, x.args) : true
    return map(collect(eachmatch(r"^ *(callback = .*)$"m, text))) do m
        ex = Meta.parse(String(m[1]); raise = false)
        call = ex isa Expr && ex.head === :(=) ? ex.args[2] : nothing
        ok = call isa Expr && call.head === :macrocall && call.args[1] === Symbol("@cfunction") &&
             length(call.args) == 5 && call.args[4] isa Union{Symbol,Expr} && Meta.isexpr(call.args[5], :tuple) &&
             named(call.args[4]) && named(call.args[5])
        (String(m[1]), ok)
    end
end

# ── PE images ────────────────────────────────────────────────────────────────

"""
    pe_link_times(path) -> (; header::UInt32, debug::Vector{UInt32})

The link-time fields of a PE32+ image: the COFF file header's `TimeDateStamp`
and each debug directory entry's (empty when the image has no debug directory).
lld and GNU ld write the clock into them unless the link says not to
(`test_reproducible_link.jl`). Read from the file, so no tool is involved.
"""
function pe_link_times(path::AbstractString)
    open(path) do io
        at(off, T) = (seek(io, off); ltoh(read(io, T)))
        pe = Int(at(0x3c, UInt32))
        at(pe, UInt32) == 0x00004550 || error("$path: no PE signature")
        nsections = Int(at(pe + 6, UInt16))
        header = at(pe + 8, UInt32)
        opt = pe + 24                            # after "PE\0\0" and the COFF header
        at(opt, UInt16) == 0x20b || error("$path: not a PE32+ image")
        sections = opt + Int(at(pe + 20, UInt16))
        debug = UInt32[]
        if at(opt + 108, UInt32) > 6             # NumberOfRvaAndSizes reaches the debug entry
            rva, size = Int(at(opt + 112 + 6 * 8, UInt32)), Int(at(opt + 116 + 6 * 8, UInt32))
            for s in (sections + 40i for i in 0:nsections-1)
                va, vsize = Int(at(s + 12, UInt32)), Int(at(s + 8, UInt32))
                rawsize, raw = Int(at(s + 16, UInt32)), Int(at(s + 20, UInt32))
                if size > 0 && va <= rva < va + max(vsize, rawsize)
                    dir = rva - va + raw
                    append!(debug, at(dir + 28k + 4, UInt32) for k in 0:size ÷ 28 - 1)
                    break
                end
            end
        end
        return (; header, debug)
    end
end

# ── Source text ──────────────────────────────────────────────────────────────

"""
    compiler_source() -> String

The source of `module Compiler` as one text: `src/Builder/Compiler.jl` with
each `include("Compiler/<File>.jl")` line replaced by that file's text, in
include order. For a test that pins a call site by reading the source, or
takes a function's text to put a neutered definition back: which file of
`src/Builder/Compiler/` holds the function is not what such a test is about.
A file of that folder the module does not include is an error, since the text
would silently lack it.
"""
function compiler_source()
    dir = joinpath(REPO_ROOT, "src", "Builder")
    spliced = String[]
    text = replace(read(joinpath(dir, "Compiler.jl"), String),
                   r"^include\(\"Compiler/[A-Za-z0-9_]+\.jl\"\)$"m => function (line)
                       file = String(match(r"\"(.*)\"", line).captures[1])
                       push!(spliced, basename(file))
                       rstrip(read(joinpath(dir, file), String), '\n')
                   end)
    on_disk = filter(endswith(".jl"), readdir(joinpath(dir, "Compiler")))
    sort(spliced) == sort(on_disk) ||
        error("compiler_source: Compiler.jl includes $(length(spliced)) file(s) of Compiler/, the folder has " *
              "$(length(on_disk)): $(join(symdiff(spliced, on_disk), ", "))")
    return text
end

end # module TestSupport
