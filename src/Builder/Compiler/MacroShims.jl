# Compiler/MacroShims.jl - part of `module Compiler`, included by Builder/Compiler.jl.
# The macro-shim unit (`[wrap.macros]`, `[wrap] shim_defines`):
# `generate_macro_shims`, and the check that its headers resolve inside the
# project (`verify_shim_headers`).

# =============================================================================
# MACRO-SHIM HEADER-COLLISION GUARD
# -----------------------------------------------------------------------------
# The generated macro-shim TU (replibuild_shims.c) is emitted under the build
# cache, NOT inside the vendored source tree, so a bare `#include "foo.h"` cannot
# resolve foo.h as a sibling the way the library's own TUs do — it rides the -I
# search path and can fall through to a system-installed copy of foo.h at a
# DIFFERENT version, silently baking wrong [wrap.macros] values with no other
# symptom. (BLAKE3 hit exactly this: /usr/include/blake3.h from libblake3-1.8.4
# shadowed the vendored 1.8.5 header, so BLAKE3_VERSION_STRING came out "1.8.4".)
# These verify each direct shim include resolves inside the project/dep tree.
# =============================================================================

"""
Return the resolved absolute paths of `shim_file`'s DIRECT includes that fall
OUTSIDE `allowed_roots`. Empty ⇒ every shim header came from the project/dep tree.
A shim header that does not resolve at all (missing) is a compile error, not a
collision, and is deliberately NOT reported here.
"""
function _shim_headers_out_of_tree(shim_file::String, probe::Cmd,
                                   extra_flags::Vector{String},
                                   allowed_roots::Vector{String})::Vector{String}
    # Compare paths in one canonical spelling. On Windows `realpath` hands back
    # `\` separators and the filesystem is case-insensitive, so the containment
    # test below — which was written as `startswith(rp, root * "/")` — could
    # never match: every resolved header looked out-of-tree, and the guard
    # flagged the correctly-vendored header as a collision. That fails the build
    # for exactly the packages the guard exists to protect.
    #
    # Only the comparison is normalized; `offenders` keeps the real path, since
    # that string is what the error message shows the user.
    _canon(p) = _canon_path(p)

    norm_roots = String[]
    for r in allowed_roots
        try
            push!(norm_roots, _canon(realpath(abspath(r))))
        catch
        end
    end

    errbuf = IOBuffer()
    try
        run(pipeline(ignorestatus(`$probe -fsyntax-only -H $extra_flags $shim_file`),
                     stdout = devnull, stderr = errbuf))
    catch
        return String[]   # probe compiler unavailable → never block the build on the guard
    end

    offenders = String[]
    for line in split(String(take!(errbuf)), '\n')
        # `-H` prints the include tree; a SINGLE leading dot marks a direct include
        # of the TU (one of the shim headers). `..`/deeper are transitive includes.
        m = match(r"^\.[ \t]+(.+)$", line)
        m === nothing && continue
        inc = strip(String(m.captures[1]))
        rp = try realpath(inc) catch; abspath(inc) end
        rpc = _canon(rp)
        if !any(root -> rpc == root || startswith(rpc, root * "/"), norm_roots)
            push!(offenders, rp)
        end
    end
    return offenders
end

"""
    _shim_allowed_roots(config) -> Vector{String}

Where a shim header may resolve to: the project root, the build cache (git
clones and unpacked archives live under it), and the path of every local
dependency, which is the project's own by declaration wherever it sits. A
local dependency outside the root used to be refused like a system header
(2026-11-07).
"""
function _shim_allowed_roots(config::RepliBuildConfig)::Vector{String}
    roots = [config.project.root, get_cache_path(config)]
    for dep in values(config.dependencies.items)
        dep.type == "local" && !isempty(dep.path) &&
            push!(roots, abspath(joinpath(config.project.root, dep.path)))
    end
    return roots
end

"""
    verify_shim_headers(config, shim_file)

Hard-error if the generated macro shim resolved any [wrap] shim_header to a path
outside the project/dependency tree (see the section comment above). No-op when the
package declares no macros or shim defines, or no shim headers, or when the shim
file is absent.
"""
function verify_shim_headers(config::RepliBuildConfig, shim_file::String)
    isempty(config.wrap.macros) && isempty(config.wrap.shim_defines) && return
    isempty(config.wrap.shim_headers) && return
    isfile(shim_file) || return

    probe    = _probe_compiler(config.wrap.language)
    incflags = include_args(config)
    # -I/-D carried in [compile].flags steer which header wins and which #if branch
    # of it the shim sees; the [compile].defines table feeds the same resolution.
    # So do the folders `discover` puts there (`discovered_include_path`).
    flags    = get_compile_flags(config)
    userID   = String[f for (i, f) in enumerate(flags)
                      if startswith(f, "-I") || startswith(f, "-D") || f in ("-iquote", "-idirafter") ||
                         (i > 1 && flags[i - 1] in ("-iquote", "-idirafter"))]
    defflags = ["-D$(k)=$(v)" for (k, v) in config.compile.defines]
    extra    = vcat(userID, incflags, defflags)

    offenders = _shim_headers_out_of_tree(shim_file, probe, extra, _shim_allowed_roots(config))
    isempty(offenders) && return

    error("""
    RepliBuild: macro-shim header collision detected.

    The generated macro shim resolved a [wrap] shim_header to a path OUTSIDE the
    project/dependency tree:

    $(join(["    → " * o for o in unique(offenders)], "\n"))

    This compiles the shim against a foreign copy of the header (typically a
    system-installed -dev package at a different version) and bakes wrong values
    into every [wrap.macros] entry, or builds that copy's implementation for
    [wrap] shim_defines — with no other symptom.

    Fix in the package replibuild.toml:
      • reference the header by its in-clone subpath in [wrap] shim_headers
        (e.g. "c/blake3.h" instead of "blake3.h"), or
      • add the directory holding the vendored header to [compile] flags as
        -I<dir> so it precedes the system include path.
    """)
end

"""
Generate a C/C++ shim file to instantiate requested macros as typed functions
so they appear in the DWARF metadata and can be wrapped.

`[wrap] shim_defines` go at the top of the same file, before its `#include`s:
with `STB_IMAGE_IMPLEMENTATION` defined there, the file compiles a single-header
library's implementation section into the library. The file is written when
either key has entries; with no macros it holds only the defines and includes.
"""
function generate_macro_shims(config::RepliBuildConfig, cpp_files::Vector{String})::Vector{String}
    if isempty(config.wrap.macros) && isempty(config.wrap.shim_defines)
        return cpp_files
    end

    cache_dir = get_cache_path(config)
    mkpath(cache_dir)
    ext = config.wrap.language == :c ? "c" : "cpp"
    dummy_file = joinpath(cache_dir, "replibuild_shims.$ext")

    open(dummy_file, "w") do io
        println(io, "// Auto-generated by RepliBuild to wrap macros into typed functions")

        # Here and nowhere else: a -D in [compile] flags would reach every file
        # the build compiles, and a second file including the header would then
        # define every function of the implementation section again.
        if !isempty(config.wrap.shim_defines)
            println(io, "// [wrap] shim_defines")
            for d in config.wrap.shim_defines
                println(io, ConfigurationManager.shim_define_line(d))
            end
        end

        for header in config.wrap.shim_headers
            if startswith(header, "<") || startswith(header, "\\\"")
                println(io, "#include $header")
            else
                println(io, "#include \"$header\"")
            end
        end
        println(io, "")

        # Defines only: the includes above are the whole file.
        isempty(config.wrap.macros) && return

        # A shim has to reach the wrapper's function list, and the two object
        # formats name DIFFERENT mechanisms for that.
        #
        #   ELF — `visibility("default")` is load-bearing: a project built with
        #   `-fvisibility=hidden` (box2d3) turns every shim local otherwise, and
        #   the wrapper's `nm -g --defined-only` list loses all of them.
        #
        #   PE — export is OPT-IN and `visibility("default")` is INERT for it.
        #   The shim was defined in the DLL and absent from the export
        #   directory, which is the list the wrapper reads on Windows
        #   (_pe_exported_names), so every `[wrap.macros]` entry silently
        #   vanished from the generated module. Measured on Hub pcre2: 14 shims
        #   defined by `nm -g`, 0 exported, 0 wrapped.
        #
        # Keyed on `_WIN32` rather than `Sys.iswindows()` because it is the
        # COMPILER's target that decides, not the host running RepliBuild.
        # `used` survives LTO internalization on both.
        println(io, "#if defined(_WIN32)")
        println(io, "#  define RB_SHIM_EXPORT __attribute__((used)) __declspec(dllexport)")
        println(io, "#else")
        println(io, "#  define RB_SHIM_EXPORT __attribute__((used, visibility(\"default\")))")
        println(io, "#endif")
        println(io, "")

        for (macro_name, def) in config.wrap.macros
            ret_type = get(def, "ret", "void")
            args = get(def, "args", String[])
            
            # Create parameter string (e.g. "void* arg0, const char* arg1")
            param_strs = String[]
            arg_names = String[]
            for (i, arg_t) in enumerate(args)
                pname = "arg$(i-1)"
                push!(param_strs, "$arg_t $pname")
                push!(arg_names, pname)
            end
            
            # RB_SHIM_EXPORT — see the per-format reasoning above the loop.
            sig = "RB_SHIM_EXPORT $ret_type replibuild_shim_$macro_name($(join(param_strs, ", ")))"
            println(io, "$sig {")

            # If "args" key is present → function-like macro, emit MACRO(args...)
            # If "args" key is absent → value macro, emit bare MACRO
            if haskey(def, "args")
                call_str = "$macro_name($(join(arg_names, ", ")))"
            else
                call_str = macro_name
            end
            if ret_type == "void"
                println(io, "    $call_str;")
            else
                println(io, "    return $call_str;")
            end
            println(io, "}")
            println(io, "")
        end
    end

    return vcat(cpp_files, [dummy_file])
end
