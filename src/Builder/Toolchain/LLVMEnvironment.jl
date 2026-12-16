#!/usr/bin/env julia
# LLVMEnvironment.jl - Complete LLVM Toolchain Environment Manager
# Isolates and manages the RepliBuild-specific LLVM 20.1.2 installation
# Ensures all RepliBuild operations use the local toolchain without polluting system environment

module LLVMEnvironment

import ..PROJECT_ROOT
import ..Tools
using Pkg

# Conditional import - will try to use LLVM_full_assert_jll if available
# We avoid __init__ evaluation to ensure safe loading in clean environments.

"""
LLVM toolchain configuration and paths
Represents the complete isolated LLVM ecosystem
Can source from either in-tree LLVM or LLVM_full_assert_jll
"""
struct LLVMToolchain
    # Root paths
    root::String
    bin_dir::String
    lib_dir::String
    include_dir::String
    libexec_dir::String
    share_dir::String

    # Version info
    version::String
    version_major::Int
    version_minor::Int
    version_patch::Int

    # Core tools
    tools::Dict{String,String}

    # Libraries
    libraries::Dict{String,String}

    # Compiler flags
    cxxflags::Vector{String}
    ldflags::Vector{String}
    libs::String

    # Environment variables
    env_vars::Dict{String,String}

    # Isolated environment flag
    isolated::Bool

    # Toolchain source: "intree" or "jll"
    source::String
end

"""
Global LLVM toolchain instance (lazy initialization)
"""
const GLOBAL_LLVM_TOOLCHAIN = Ref{Union{LLVMToolchain,Nothing}}(nothing)

"""
    get_replibuild_llvm_root() -> String

Get the absolute path to RepliBuild's in-tree LLVM installation.
"""
function get_replibuild_llvm_root()
    # In-tree LLVM lives in <package root>/LLVM. PROJECT_ROOT is derived from
    # @__DIR__ so this resolves correctly wherever the package is installed.
    llvm_root = joinpath(PROJECT_ROOT, "LLVM")

    if !isdir(llvm_root)
        error("RepliBuild in-tree LLVM not found at: $llvm_root\n" *
              "Install LLVM and use the system/JLL toolchain, or place an LLVM tree there.")
    end

    return abspath(llvm_root)
end

"""
    get_jll_llvm_root() -> Union{String,Nothing}

Get the absolute path to LLVM_full_assert_jll installation if available.
Returns nothing if LLVM_full_assert_jll is not installed.
"""
function get_jll_llvm_root()
    pkg_id = Base.identify_package("LLVM_full_assert_jll")
    if pkg_id === nothing
        return nothing
    end

    try
        jll = Base.require(pkg_id)

        # Prefer artifact system over older fields
        if hasproperty(jll, :artifacts)
            return first(values(jll.artifacts))
        elseif hasproperty(jll, :artifact_dir)
            return jll.artifact_dir
        elseif hasproperty(jll, :artifact_path)
            return jll.artifact_path
        else
            @warn "LLVM_full_assert_jll has no exposed artifact path"
            return nothing
        end
    catch e
        @warn "Failed to read LLVM_full_assert_jll root: $e"
        return nothing
    end
end

"""
get_llvm_root(source::Symbol=:auto; config=nothing) -> Tuple{String,String}

Determine which LLVM root to use based on priority:
1. Project TOML config (if present and valid)
2. LLVM_full_assert_jll (if installed)
3. In-tree LLVM (if exists)
4. System LLVM (search /usr, /usr/local, etc.)
"""

function get_llvm_root(source::Symbol=:auto; config=nothing)
    # 1. User TOML override
    if config !== nothing && haskey(config, :llvm) && haskey(config.llvm, "root")
        user_root = config.llvm["root"]
        if !isempty(user_root) && isdir(user_root)
            src = get(config.llvm, "source", "custom")
            @info "Using LLVM root from TOML: $user_root"
            return (abspath(user_root), src)
        else
            @warn "Invalid LLVM root in TOML: $user_root — falling back"
        end
    end

    # 2. System LLVM (preferred — use what's installed on the system)
    if source == :auto || source == :system
        system_root = find_system_llvm()
        if system_root !== nothing
            return (system_root, "system")
        end
    end

    # 3. JLL fallback
    if source == :jll || source == :auto
        jll_root = get_jll_llvm_root()
        if jll_root !== nothing && isdir(jll_root)
            return (abspath(jll_root), "jll")
        elseif source == :jll
            error("LLVM_full_assert_jll requested but unavailable")
        end
    end

    # 4. In-tree fallback (only if explicitly requested)
    if source == :intree
        intree_root = get_replibuild_llvm_root()
        return (intree_root, "intree")
    end

    # No LLVM found
    error("LLVM Toolchain not found. RepliBuild requires an LLVM installation with clang++. Please install LLVM or set LLVM_CONFIG environment variable.")
end

"""
The LLVM major version Tier 2 requires.

CANONICAL. `EnvironmentDoctor` imports this rather than declaring its own — it
used to hold a second copy, and the versioned probe names next to it
(`"llvm-config-21"`) were string literals that could not follow it anyway.
`src/mlir/build.sh` reads it from this line, so the two cannot disagree.

22, not 21 (2026-12-04). clang 21 writes no linkage name on a constructor's or
destructor's in-class declaration, and the build finds a class's constructors
through those declarations: with clang 21 a `std::string` parameter took no
Julia `String`, its constructor not being found. CI builds and tests against
LLVM 22 and 23, so 21 was a floor nothing measured.
"""
const MIN_LLVM_VERSION = 22

"""
Ceiling for the generated `/usr/lib/llvm-N` probe list on Debian-style layouts.

Nothing breaks when LLVM passes it — an Arch-style `/usr` prefix and an explicit
`LLVM_CONFIG` are both found without any versioned path — the generated list
just stops naming new versions. Raise it when that becomes the common case.
"""
const MAX_PROBED_LLVM_VERSION = 30

"""
    _llvm_major_of(llvm_config_path) -> Int

Major version an install reports, or 0 if it cannot be asked. Used to gate a
candidate prefix; a prefix that cannot answer is not a usable install.
"""
function _llvm_major_of(llvm_config_path::AbstractString)::Int
    out = try
        read(pipeline(`$llvm_config_path --version`, stderr=devnull), String)
    catch
        return 0
    end
    m = match(r"^\s*(\d+)", out)
    m === nothing ? 0 : parse(Int, m.captures[1])
end

"""
    _best_llvm_prefix(search_paths, exe) -> Union{String,Nothing}

The NEWEST prefix in `search_paths` that is a complete LLVM install meeting
`MIN_LLVM_VERSION`, or `nothing`.

Split out as a testability seam — the same reason `parse_dwarf_dump` is one:
the decision can then be driven over fabricated prefixes, with no LLVM
installed and no dependence on what this box happens to have.

**Two defects it replaces, both in the loop this came from.** It returned on the
FIRST prefix carrying `clang++` + `llvm-config`, with no version check at all —
so on a Debian box whose default `/usr` LLVM is too old, that was the answer and
the versioned tree holding a supported one was never reached. And a prefix
that answers `--version` with something unparseable now scores 0 and is skipped,
rather than being accepted as a working install.
"""
function _best_llvm_prefix(search_paths, exe::AbstractString)::Union{String,Nothing}
    best_prefix = nothing
    best_major  = 0
    for prefix in search_paths
        bin_dir = joinpath(prefix, "bin")
        isdir(bin_dir) || continue

        clang_path = joinpath(bin_dir, "clang++" * exe)
        llvm_config_path = joinpath(bin_dir, "llvm-config" * exe)
        (isfile(clang_path) && isfile(llvm_config_path)) || continue

        # A prefix without lib/ and include/ is a driver, not an install.
        (isdir(joinpath(prefix, "lib")) && isdir(joinpath(prefix, "include"))) || continue

        major = _llvm_major_of(llvm_config_path)
        major >= MIN_LLVM_VERSION || continue
        if major > best_major
            best_prefix, best_major = prefix, major
        end
    end
    return best_prefix
end

"""
    _resolve_tool_path(spec) -> Union{String,Nothing}

Locate a tool named by `spec`: the path as given, `spec.exe` on Windows, then
`Sys.which`. A user who follows the "set LLVM_CONFIG=…/llvm-config" error
(Unix habit, no `.exe`) must not be told the file does not exist.
"""
function _resolve_tool_path(spec::AbstractString)::Union{String,Nothing}
    isempty(spec) && return nothing
    isfile(spec) && return abspath(spec)
    if Sys.iswindows() && !endswith(lowercase(spec), ".exe")
        exe = spec * ".exe"
        isfile(exe) && return abspath(exe)
    end
    w = Sys.which(spec)
    w !== nothing && isfile(w) && return w
    return nothing
end

"""
    _prefix_from_llvm_config(llvm_config) -> Union{String,Nothing}

Install root of an llvm-config binary. Prefer the Windows path of the binary
itself: MSYS2 `llvm-config --prefix` often prints `/clang64`, which Julia
cannot see. `--prefix` is used when that layout check is awkward.
"""
function _prefix_from_llvm_config(llvm_config::AbstractString)::Union{String,Nothing}
    parent = dirname(dirname(abspath(llvm_config)))
    if isdir(joinpath(parent, "lib")) && isdir(joinpath(parent, "include"))
        return parent
    end
    prefix = try
        strip(readchomp(`$llvm_config --prefix`))
    catch
        ""
    end
    if !isempty(prefix) && isdir(joinpath(prefix, "lib")) && isdir(joinpath(prefix, "include"))
        return prefix
    end
    isdir(parent) && return parent
    !isempty(prefix) && isdir(prefix) && return prefix
    return nothing
end

"""
    find_system_llvm() -> Union{String,Nothing}

Search common system paths for LLVM installation.
Returns the root directory if found, nothing otherwise.
"""
function find_system_llvm()
    # Windows binaries carry the suffix; `isfile("…/bin/clang++")` is false on a
    # perfectly good install, so the probe below has to ask for the real name.
    exe = Sys.iswindows() ? ".exe" : ""

    # `LLVM_CONFIG` is what the "LLVM Toolchain not found" error has always told
    # the user to set. Honour it here rather than inventing a second name.
    llvm_config_env = get(ENV, "LLVM_CONFIG", "")
    if !isempty(llvm_config_env)
        resolved = _resolve_tool_path(llvm_config_env)
        if resolved === nothing
            @warn "LLVM_CONFIG is set but names no existing file — ignoring it" LLVM_CONFIG=llvm_config_env
        else
            root = _prefix_from_llvm_config(resolved)
            if root === nothing
                @warn "LLVM_CONFIG is set but its install has no lib/ and include/ — ignoring it" LLVM_CONFIG=llvm_config_env
            else
                return root
            end
        end
    end

    # Common LLVM installation prefixes
    search_paths = if Sys.iswindows()
        # MSYS2 environment roots, CLANG64 first, and for two reasons that both
        # matter: it is the `x86_64-w64-windows-gnu` environment matching Julia's
        # own mingw-w64 build (so wrapper DLLs share the loading process's C++
        # ABI), and it is the only MSYS2 repo that ships MLIR — which Tier 2
        # needs. UCRT64/MINGW64 are searched after it as a courtesy; they can
        # host clang but carry no MLIR.
        msys_root = get(ENV, "MSYS2_ROOT", "C:/msys64")
        [
            joinpath(msys_root, "clang64"),
            joinpath(msys_root, "ucrt64"),
            joinpath(msys_root, "mingw64"),
            "C:/Program Files/LLVM",
        ]
    else
        # Distro layouts, then Debian/Ubuntu's versioned trees generated from the
        # SUPPORTED RANGE rather than listed by hand.
        #
        # The hand-written list this replaces ran `llvm-20` down to `llvm-15` —
        # every entry BELOW the 21 minimum, and 21+ absent entirely. So on a
        # Debian box with LLVM 22 at /usr/lib/llvm-22 the search walked straight
        # past the only usable install, and if it hit llvm-20 the caller got a
        # failure deep inside CMake naming a missing header instead of "too old".
        vcat(["/usr", "/usr/local", "/opt/llvm"],
             ["/usr/lib/llvm-$v" for v in MAX_PROBED_LLVM_VERSION:-1:MIN_LLVM_VERSION])
    end

    best_prefix = _best_llvm_prefix(search_paths, exe)
    best_prefix === nothing || return best_prefix

    # PATH last: hardcoded MSYS/Unix prefixes win so a JLL llvm-config on PATH
    # cannot shadow the system toolchain this port targets.
    which_config = _resolve_tool_path("llvm-config")
    if which_config !== nothing
        root = _prefix_from_llvm_config(which_config)
        root !== nothing && return root
    end

    return nothing
end

"""
    discover_llvm_tools(llvm_root::String, source::String="intree") -> Dict{String,String}

Probe the LLVM install for the tools `get_tool` actually serves.
Returns a dict of bare name → absolute path. Missing names are omitted;
callers that need a tool this table does not probe go through PATH
(`BuildBridge.execute` falls back to the bare command when the lookup
misses). cmake/nm/pkg-config are not LLVM tools and are not listed here.

# Arguments
- `llvm_root`: Root directory of LLVM installation
- `source`: "intree" uses tools/, "jll"/"system" use bin/
"""
function discover_llvm_tools(llvm_root::String, source::String="intree")
    tools = Dict{String,String}()
    # JLL and system packages use standard bin/ directory, in-tree uses tools/
    tools_dir = (source == "jll" || source == "system") ? joinpath(llvm_root, "bin") : joinpath(llvm_root, "tools")

    if !isdir(tools_dir)
        @warn "LLVM tools directory not found: $tools_dir"
        return tools
    end

    # Probe only names `get_tool` / `BuildBridge.execute` look up from this
    # dict. llvm-link/opt/llc/llvm-dis and friends are invoked as backticks
    # or via `resolve_tool` (a separate PATH/C-bucket resolver); cmake/nm/
    # pkg-config are not LLVM tools. Versioned names (`clang-20`) go stale
    # the moment the box upgrades — `execute` already falls back to the
    # bare command when the table misses, so they are omitted.
    essential_tools = [
        "clang", "clang++",
        "llvm-as", "llvm-config",
    ]

    # Windows tools are `clang++.exe`, not `clang++`. The KEY stays the bare name
    # — callers ask for `get_tool("clang++")` on every platform — while the value
    # is the real path, suffix and all. Without this the loop finds nothing at
    # all on Windows and the toolchain reports zero tools from a complete install.
    exe = Sys.iswindows() ? ".exe" : ""

    for tool_name in essential_tools
        tool_path = joinpath(tools_dir, tool_name * exe)

        # Check if it exists (might be a symlink)
        if isfile(tool_path) || islink(tool_path)
            tools[tool_name] = tool_path
        end
    end

    return tools
end

"""
    discover_llvm_libraries(llvm_root::String) -> Dict{String,String}

Discover LLVM shared libraries.
"""
function discover_llvm_libraries(llvm_root::String)
    libraries = Dict{String,String}()
    lib_dir = joinpath(llvm_root, "lib")

    if !isdir(lib_dir)
        @warn "LLVM lib directory not found: $lib_dir"
        return libraries
    end

    # Key LLVM libraries
    key_libs = [
        "libLLVM.so.20.1jl",
        "libLLVM-20jl.so",
        "libclang.so.20.1.2jl",
        "libclang-cpp.so.20.1jl",
        "libmlir_async_runtime.so.20.1jl",
        "libmlir_float16_utils.so.20.1jl"
    ]

    # Find all shared libraries
    for (root, dirs, files) in walkdir(lib_dir)
        for file in files
            ext = splitext(file)[2]
            if ext == ".so" || contains(file, ".so.")
                lib_path = joinpath(root, file)
                lib_name = replace(file, r"\.so.*$" => "")
                lib_name = replace(lib_name, r"^lib" => "")
                libraries[lib_name] = lib_path
            end
        end
    end

    return libraries
end

"""
    query_llvm_config(llvm_config::String) -> Tuple

Query llvm-config for build configuration.
Returns (cxxflags, ldflags, libs)
"""
function query_llvm_config(llvm_config::String)
    cxxflags = String[]
    ldflags = String[]
    libs = ""

    try
        # Get C++ flags
        cxx_output = strip(read(`$llvm_config --cxxflags`, String))
        cxxflags = split(cxx_output)

        # Get linker flags
        ld_output = strip(read(`$llvm_config --ldflags`, String))
        ldflags = split(ld_output)

        # Get libraries
        libs = strip(read(`$llvm_config --libs core support`, String))

    catch e
        @warn "Failed to query llvm-config: $e"
    end

    return (cxxflags, ldflags, libs)
end

"""
    parse_llvm_version(version_str::String) -> Tuple{Int,Int,Int}

Parse LLVM version string into (major, minor, patch).
"""
function parse_llvm_version(version_str::String)
    # Remove trailing 'jl' suffix if present
    clean_version = replace(version_str, r"jl$" => "")

    parts = split(clean_version, '.')
    major = length(parts) >= 1 ? parse(Int, parts[1]) : 0
    minor = length(parts) >= 2 ? parse(Int, parts[2]) : 0
    patch = length(parts) >= 3 ? parse(Int, parts[3]) : 0

    return (major, minor, patch)
end

"""
    build_environment_vars(llvm_root::String, bin_dir::String, lib_dir::String, source::String) -> Dict{String,String}

Build environment variables for isolated LLVM toolchain.
"""
function build_environment_vars(llvm_root::String, bin_dir::String, lib_dir::String, source::String)
    env_vars = Dict{String,String}()

    # The list separator for PATH-shaped variables is `;` on Windows and `:`
    # everywhere else. Hardcoding `:` does not fail loudly on Windows — it
    # produces one unparseable PATH entry, so the prepended LLVM bin directory
    # is silently not on PATH and every tool lookup falls through to whatever
    # the ambient environment happens to have (or nothing).
    sep = Sys.iswindows() ? ";" : ":"

    # PATH - prepend LLVM bin directory
    current_path = get(ENV, "PATH", "")
    env_vars["PATH"] = isempty(current_path) ? bin_dir : "$bin_dir$sep$current_path"

    # LLVM-specific variables
    env_vars["LLVM_ROOT"] = llvm_root
    env_vars["LLVM_DIR"] = lib_dir  # For CMake find_package
    env_vars["Clang_DIR"] = lib_dir

    # For system toolchains, DO NOT set library/include paths to avoid breaking default search paths
    if source == "system"
        # Force clear LD_LIBRARY_PATH and CPATH to avoid Julia's libs from interfering with system tools
        env_vars["LD_LIBRARY_PATH"] = ""
        env_vars["CPATH"] = ""
        return env_vars
    end

    # LD_LIBRARY_PATH - add LLVM lib directory
    current_ld_path = get(ENV, "LD_LIBRARY_PATH", "")
    env_vars["LD_LIBRARY_PATH"] = isempty(current_ld_path) ? lib_dir : "$lib_dir$sep$current_ld_path"

    # LIBRARY_PATH - for linking
    current_lib_path = get(ENV, "LIBRARY_PATH", "")
    env_vars["LIBRARY_PATH"] = isempty(current_lib_path) ? lib_dir : "$lib_dir$sep$current_lib_path"

    # CPATH - for C/C++ includes
    include_dir = joinpath(llvm_root, "include")
    current_cpath = get(ENV, "CPATH", "")
    env_vars["CPATH"] = isempty(current_cpath) ? include_dir : "$include_dir$sep$current_cpath"

    return env_vars
end

"""
    check_tool_version_coherence(tools::Dict{String,String}, expected_major::Int)

Verify that critical LLVM tools report the same major version as llvm-config.
Warns on mismatch to surface potential IR incompatibilities from mixed-version toolchains.
"""
function check_tool_version_coherence(tools::Dict{String,String}, expected_major::Int)
    expected_major <= 0 && return
    # Only names this dict actually holds after `discover_llvm_tools`.
    # llvm-link/opt/llc are PATH/`resolve_tool` tools, not table entries.
    critical_tools = ["clang", "clang++", "llvm-as"]
    for tool_name in critical_tools
        tool_path = get(tools, tool_name, "")
        isempty(tool_path) && continue
        (isfile(tool_path) || islink(tool_path)) || continue
        try
            output = strip(read(`$tool_path --version`, String))
            m = match(r"version\s+(\d+)\.\d+", output)
            m === nothing && continue
            tool_major = parse(Int, m[1])
            if tool_major != expected_major
                @warn "LLVM version mismatch: $tool_name reports v$tool_major but llvm-config reports v$expected_major. This may cause IR incompatibilities." tool_path
            end
        catch
            continue
        end
    end
end

"""
    init_toolchain(;isolated::Bool=true, config=nothing, source::Symbol=:auto) -> LLVMToolchain

Initialize the LLVM toolchain.

# Arguments
- `isolated::Bool`: If true, uses RepliBuild's local LLVM. If false, allows system LLVM fallback.
- `config`: Optional RepliBuildConfig - reads paths from TOML if provided
- `source::Symbol`: Toolchain source - :auto (prefer JLL), :intree (force in-tree), :jll (force JLL)

# Returns
- `LLVMToolchain`: Configured toolchain instance

# Priority:
1. If config provided and has llvm.root → use TOML paths
2. If config empty → auto-discover based on source preference
3. Validate all tools exist, discover if missing
"""
function init_toolchain(; isolated::Bool=true, config=nothing, source::Symbol=:auto)
    # Read from config struct first (source of truth), or auto-discover
    (llvm_root, toolchain_source) = if config !== nothing && !isempty(config.llvm.version)
        (root, src) = get_llvm_root(config.llvm.toolchain)
        (root, String(config.llvm.toolchain))
    else
        (root, src) = get_llvm_root(source)
        (root, src)
    end

    # Setup paths (JLL and system use bin/, in-tree uses tools/)
    bin_dir = (toolchain_source == "jll" || toolchain_source == "system") ? joinpath(llvm_root, "bin") : joinpath(llvm_root, "tools")
    lib_dir = joinpath(llvm_root, "lib")
    include_dir = joinpath(llvm_root, "include")
    libexec_dir = joinpath(llvm_root, "libexec")
    share_dir = joinpath(llvm_root, "share")

    # Verify critical directories
    for (name, dir) in [("bin", bin_dir), ("lib", lib_dir), ("include", include_dir)]
        if !isdir(dir)
            error("Critical LLVM directory missing: $name at $dir")
        end
    end

    # Get version.
    #
    # The `.exe` matters: without it `isfile` is false for every Windows install,
    # and the fallback below is not a harmless default — it is a SILENT WRONG
    # ANSWER. `20.1.2jl` is a *Julia* libLLVM version, so a machine with system
    # LLVM 22 would report 20, then `check_tool_version_coherence` would warn
    # "llc reports v22 but llvm-config reports v20" about every correctly-matched
    # tool in a coherent toolchain. The version also feeds `query_llvm_config`
    # below, so getting it wrong misreports cxxflags/ldflags too.
    llvm_config = joinpath(bin_dir, "llvm-config" * (Sys.iswindows() ? ".exe" : ""))
    version_str = "20.1.2jl"  # Default

    if isfile(llvm_config)
        try
            version_str = String(strip(read(`$llvm_config --version`, String)))
        catch
            @warn "Could not query LLVM version, using default: $version_str"
        end
    else
        # Previously silent. A missing llvm-config means every version-derived
        # decision below rests on a literal, so say so.
        @warn "llvm-config not found — LLVM version falls back to a hardcoded default, " *
              "and version-coherence warnings from here on are unreliable" llvm_config version_str
    end

    (major, minor, patch) = parse_llvm_version(String(version_str))

    tools = discover_llvm_tools(llvm_root, toolchain_source)
    check_tool_version_coherence(tools, major)

    # Validate tools exist, warn if missing
    for (name, path) in tools
        if !isfile(path) && !islink(path)
            @warn "Tool specified in TOML not found: $name at $path"
        end
    end

    libraries = discover_llvm_libraries(llvm_root)

    # Query llvm-config
    (cxxflags, ldflags, libs) = query_llvm_config(llvm_config)

    # Build environment variables
    env_vars = build_environment_vars(llvm_root, bin_dir, lib_dir, toolchain_source)

    toolchain = LLVMToolchain(
        llvm_root,
        bin_dir,
        lib_dir,
        include_dir,
        libexec_dir,
        share_dir,
        version_str,
        major,
        minor,
        patch,
        tools,
        libraries,
        cxxflags,
        ldflags,
        libs,
        env_vars,
        isolated,
        toolchain_source
    )

    return toolchain
end

"""
    get_toolchain() -> LLVMToolchain

Get or initialize the global LLVM toolchain.
"""
function get_toolchain()
    if GLOBAL_LLVM_TOOLCHAIN[] === nothing
        GLOBAL_LLVM_TOOLCHAIN[] = init_toolchain()
    end
    return GLOBAL_LLVM_TOOLCHAIN[]
end

"""
    _overlay_env(base, overlay; casefold=Sys.iswindows()) -> Dict{String,String}

`base` (a dict, or `ENV`) with every key of `overlay` set to its value. A key
mapped to `""` stays set and empty. That is how `build_environment_vars`
force-clears `LD_LIBRARY_PATH` and `CPATH` for a system toolchain, and it is
not the same as leaving the inherited value in place.

`casefold` is for Windows, where variable names are case-insensitive. An
inherited `Path` or `CLANG_DIR` is dropped before ours is added. Otherwise the
child gets both spellings, and which one it reads depends on the order of its
environment block.
"""
function _overlay_env(base, overlay; casefold::Bool=Sys.iswindows())
    env = Dict{String,String}(base)
    for (key, value) in overlay
        if casefold
            for old in [k for k in keys(env) if uppercase(k) == uppercase(key)]
                delete!(env, old)
            end
        end
        env[key] = value
    end
    return env
end

"""
    _env_dict(entries::Vector{String}) -> Dict{String,String}

A `Cmd`'s `env` field (`"KEY=value"` strings) as a dict. The search for `=`
starts at the second character because Windows keeps per-drive cwd entries
such as `=C:=C:\\work`, whose name begins with `=`.
"""
function _env_dict(entries::Vector{String})
    env = Dict{String,String}()
    for entry in entries
        i = findnext('=', entry, nextind(entry, firstindex(entry)))
        i === nothing && continue
        env[entry[firstindex(entry):prevind(entry, i)]] = entry[nextind(entry, i):end]
    end
    return env
end

"""
    llvm_cmd(cmd::Cmd) -> Cmd

`cmd` carrying the toolchain environment (`toolchain.env_vars`) in its own
`env`, merged over the environment it already has: its own `env` if one was
set, otherwise a copy of `ENV` taken now. This process's `ENV` is not
written. Each child gets the toolchain environment, and nothing else sees it.

This is how a tool runs under the toolchain. `BuildBridge.run_command` and
everything that goes through it use this, and so do `run_tool` and Discovery's
include scan. It replaces `with_llvm_env` on those paths because they run
concurrently. The per-TU compiles in `Compiler.compile_to_ir` run under
`Threads.@threads`, and the per-TU object compiles under `asyncmap`. Two
overlapping save/set/restore cycles on `ENV` are not nested, so the later
restore writes back the values the earlier call had set (see `with_llvm_env`).

Bare command names still resolve against the toolchain's `PATH`. libuv looks
the executable up through the child's environment, which is where the old
global `PATH` change took effect too.

# Example
```julia
run(llvm_cmd(`clang++ --version`))
```
"""
function llvm_cmd(cmd::Cmd)::Cmd
    toolchain = get_toolchain()
    base = cmd.env === nothing ? ENV : _env_dict(cmd.env)
    return setenv(cmd, _overlay_env(base, toolchain.env_vars))
end

"""
Serializes `with_llvm_env`. See there for why the lock is not a fix by itself.
"""
const _WITH_LLVM_ENV_LOCK = ReentrantLock()

"""
    with_llvm_env(f::Function)

Run `f` with the toolchain environment set in this process's `ENV`, and
restore the previous values afterwards.

Prefer `llvm_cmd`, which attaches the environment to one command and leaves
`ENV` alone. Nothing in RepliBuild calls this; `test_llvm_env_isolation.jl`
keeps it that way.

The save/set/restore cycle is global and cannot nest across tasks. Two
overlapping calls corrupt each other. Suppose A saves the user's
`LD_LIBRARY_PATH` and sets it to `""`. B saves `""`. A restores the user's
value. Then B restores `""`, which deletes the variable. The user's value is
gone, and every later subprocess inherits the wrong environment. That is how a
parallel C++ compile through `BuildBridge` used to strip `LD_LIBRARY_PATH`
from the devtests `verify` children (2026-10-02).

Calls are serialized on a lock, so overlapping calls queue instead of
interleaving. The lock does not hide `ENV` from other code: any process
started by any task while `f` runs inherits the toolchain environment. That is
why no internal path uses this. The lock also means an `f` that waits on
another task calling `with_llvm_env` deadlocks.

# Example
```julia
with_llvm_env() do
    run(`clang++ --version`)
end
```
"""
function with_llvm_env(f::Function)
    toolchain = get_toolchain()

    lock(_WITH_LLVM_ENV_LOCK) do
        # Save original environment. `nothing` means unset; a variable set to
        # "" is restored as "", not deleted.
        original_env = Dict{String,Union{String,Nothing}}()
        for (key, value) in toolchain.env_vars
            original_env[key] = get(ENV, key, nothing)
        end

        try
            # Set LLVM environment
            for (key, value) in toolchain.env_vars
                ENV[key] = value
            end

            # Execute function
            return f()
        finally
            # Restore original environment
            for (key, original_value) in original_env
                if original_value === nothing
                    delete!(ENV, key)
                else
                    ENV[key] = original_value
                end
            end
        end
    end
end

"""
    get_tool(tool_name::String) -> String

Get absolute path to an LLVM tool.
Returns empty string if tool not found.

# Example
```julia
clang_path = get_tool("clang++")
```
"""
function get_tool(tool_name::String)
    toolchain = get_toolchain()
    return get(toolchain.tools, tool_name, "")
end

"""
    has_tool(tool_name::String) -> Bool

Check if an LLVM tool is available.
"""
function has_tool(tool_name::String)
    !isempty(get_tool(tool_name))
end

"""
    get_library(lib_name::String) -> String

Get absolute path to an LLVM library.
"""
function get_library(lib_name::String)
    toolchain = get_toolchain()
    return get(toolchain.libraries, lib_name, "")
end

"""
    get_include_flags() -> Vector{String}

Get C++ include flags for LLVM headers.
"""
function get_include_flags()
    toolchain = get_toolchain()
    return ["-I$(toolchain.include_dir)"]
end

"""
    get_link_flags() -> Vector{String}

Get linker flags for LLVM libraries.
"""
function get_link_flags()
    toolchain = get_toolchain()
    flags = ["-L$(toolchain.lib_dir)"]
    # PE has no RUNPATH; GNU ld in mingw mode warns and ignores `--rpath`.
    if !Sys.iswindows()
        push!(flags, "-Wl,-rpath,$(toolchain.lib_dir)")
    end
    return flags
end

"""
    run_tool(tool_name::String, args::Vector{String}; capture_output::Bool=true)

Run an LLVM tool with isolated environment.

# Example
```julia
(output, exitcode) = run_tool("clang++", ["--version"])
```
"""
function run_tool(tool_name::String, args::Vector{String}; capture_output::Bool=true)
    tool_path = get_tool(tool_name)

    if isempty(tool_path)
        return ("Tool not found: $tool_name", 1)
    end

    # Run with LLVM environment, attached to the command (see `llvm_cmd`)
    cmd = llvm_cmd(`$tool_path $args`)

    try
        if capture_output
            output = read(cmd, String)
            return (output, 0)
        else
            run(cmd)
            return ("", 0)
        end
    catch e
        if isa(e, ProcessFailedException)
            try
                output = read(cmd, String)
                return (output, 1)
            catch
                return ("Process failed: $e", 1)
            end
        else
            return ("Error: $e", 1)
        end
    end
end

"""
    print_toolchain_info()

Print detailed information about the LLVM toolchain.
"""
function print_toolchain_info()
    toolchain = get_toolchain()

    println("="^70)
    println("LLVM Toolchain Information")
    println("="^70)
    println()
    println("🎯 Source: $(toolchain.source)")
    println()
    println(" Paths:")
    println("   Root:       $(toolchain.root)")
    println("   Bin:        $(toolchain.bin_dir)")
    println("   Lib:        $(toolchain.lib_dir)")
    println("   Include:    $(toolchain.include_dir)")
    println()
    println(" Version:")
    println("   $(toolchain.version)")
    println("   Major: $(toolchain.version_major)")
    println("   Minor: $(toolchain.version_minor)")
    println("   Patch: $(toolchain.version_patch)")
    println()
    println("Tools: ($(length(toolchain.tools)) available)")
    for (name, path) in sort(collect(toolchain.tools))
        exists = isfile(path) || islink(path)
        status = exists ? "✓" : "✗"
        println("   $status $name")
    end
    println()
    println(" Libraries: ($(length(toolchain.libraries)) available)")
    count = 0
    for (name, path) in sort(collect(toolchain.libraries))
        if count < 10  # Limit output
            exists = isfile(path)
            status = exists ? "✓" : "✗"
            println("   $status $name")
            count += 1
        end
    end
    if length(toolchain.libraries) > 10
        println("   ... and $(length(toolchain.libraries) - 10) more")
    end
    println()
    println("Environment Variables:")
    for (key, value) in sort(collect(toolchain.env_vars))
        # Truncate long paths for display
        display_value = length(value) > 60 ? value[1:57] * "..." : value
        println("   $key = $display_value")
    end
    println()
    println("Isolation: $(toolchain.isolated ? "Enabled" : "Disabled")")
    println("="^70)
end

"""
    verify_toolchain() -> Bool

Verify that the LLVM toolchain is properly installed and functional.
"""
function verify_toolchain()
    println(" Verifying LLVM Toolchain...")

    toolchain = get_toolchain()
    all_ok = true

    # Check essential tools — the ones `get_tool` actually serves.
    essential = ["clang", "clang++", "llvm-as", "llvm-config"]

    for tool in essential
        if has_tool(tool)
            println("   $tool")
        else
            println("  ❌ $tool (missing)")
            all_ok = false
        end
    end

    # Test clang++
    println("\n🧪 Testing clang++...")
    (output, exitcode) = run_tool("clang++", ["--version"])

    if exitcode == 0
        println("   clang++ is functional")
        println("     $(split(output, '\n')[1])")
    else
        println("  ❌ clang++ test failed")
        all_ok = false
    end

    # Test llvm-config
    println("\n Testing llvm-config...")
    (output, exitcode) = run_tool("llvm-config", ["--version"])

    if exitcode == 0
        println("   llvm-config is functional")
        println("     Version: $(strip(output))")
    else
        println("  ❌ llvm-config test failed")
        all_ok = false
    end

    if all_ok
        println("\n LLVM Toolchain verification PASSED")
    else
        println("\n❌ LLVM Toolchain verification FAILED")
    end

    return all_ok
end

# =============================================================================
# Per-language toolchain routing
# =============================================================================
#
# RepliBuild splits LLVM tool invocations into two language-keyed buckets:
#   * `:c`   — version-aligned with Julia's internal libLLVM (Tier 1 llvmcall
#              path needs bitcode the JIT can consume natively).
#   * `:cpp` — version-aligned with the MLIR system release (Tier 2 AOT thunks
#              build against the JLCS dialect, which tracks current MLIR).
#
# Forcing both onto one LLVM version breaks one tier or the other. Source
# language is the natural dispatch axis. See `project_per_language_toolchain_routing`.

"""
    _llvm_tool_major(tool_path) -> Int

Major version `opt`/`llvm-link`/`llvm-config` report, or 0 if unreadable.
`llvm-config --version` is a bare `22.1.8`; `opt --version` buries it in a
banner (`LLVM version 22.1.8`). One regex covers both.
"""
function _llvm_tool_major(tool_path::AbstractString)::Int
    out = try
        # A tool from a bundled directory starts only with its library path.
        read(pipeline(Tools.with_dir_env(`$tool_path --version`), stderr=devnull), String)
    catch
        return 0
    end
    m = match(r"(?m)^\s*(?:LLVM version\s+)?(\d+)", out)
    m === nothing && (m = match(r"LLVM version\s+(\d+)", out))
    m === nothing ? 0 : parse(Int, m.captures[1])
end

"""
    c_toolchain_bin_dir() -> Union{String,Nothing}

Locate the LLVM-bin directory whose `llvm-link`/`opt`/`llvm-dis` should be
used for C source. The match must track Julia's internal libLLVM major
version (`Base.libllvm_version`); a mismatched llvm-link silently drops
debug records it doesn't recognize, erasing DWARF in the linked IR and
breaking wrapper generation. On Windows the failure is louder: PATH's
MSYS2 `opt` is LLVM 22 while Julia 1.13's JLL clang is 20, and clang then
dies on `nocreateundeforpoison` (`unterminated attribute group`) instead
of naming a version.

Search order:

1. `REPLIBUILD_LLVM_C_BIN` env var (explicit override)
2. Version-matched parallel install for `Base.libllvm_version.major`,
   tried in `llvmNN/bin` (Arch) then `llvm-NN/bin` (Debian/Ubuntu) form.
   Windows looks for `llvm-link.exe` in those dirs too.
3. `Sys.which("llvm-link")` only if that binary's major equals
   `Base.libllvm_version.major` — a PATH hit of a *newer* toolchain is
   not a match, it is the defect.
4. LLVM_unified_jll's tools (`Tools.matched_llvm_bin`): the same LLVM as
   Julia's by construction, so the hatch works on a machine whose only
   system LLVM is a newer one.
5. `nothing` (no version-matched bin; caller must not use PATH)
"""
function c_toolchain_bin_dir()
    env_override = get(ENV, "REPLIBUILD_LLVM_C_BIN", "")
    if !isempty(env_override) && isdir(env_override)
        return env_override
    end
    major = Base.libllvm_version.major
    for candidate in ("/usr/lib/llvm$(major)/bin", "/usr/lib/llvm-$(major)/bin")
        _resolve_tool_path(joinpath(candidate, "llvm-link")) === nothing || return candidate
    end
    which_link = _resolve_tool_path("llvm-link")
    if which_link !== nothing && _llvm_tool_major(which_link) == major
        return dirname(which_link)
    end
    return Tools.matched_llvm_bin()
end

"""
    resolve_tool(name::String, language::Symbol=:cpp) -> String

Return the absolute path to an LLVM tool, routed by source language:
- `language === :c` → C-bucket bin (see `c_toolchain_bin_dir`); falls back to
  the bare name (system PATH) with a one-shot warning if the bucket is missing.
- `language === :cpp` (or anything else) → bare name (system PATH/default
  toolchain). Caller-side BuildBridge invocations resolve via PATH as before.

This is the only place that knows about parallel LLVM installs. Callers pass
`config.wrap.language` straight through.
"""
const _C_TOOLCHAIN_WARNED = Ref(false)

function resolve_tool(name::String, language::Symbol=:cpp)::String
    if language === :c
        bin = c_toolchain_bin_dir()
        if bin !== nothing
            candidate = _resolve_tool_path(joinpath(bin, name))
            candidate !== nothing && return candidate
        elseif !_C_TOOLCHAIN_WARNED[]
            _C_TOOLCHAIN_WARNED[] = true
            major = Base.libllvm_version.major
            @warn "LLVM C-bucket bin not found (looked for /usr/lib/llvm$(major)/bin " *
                  "and a PATH llvm-link at libLLVM $major). The C default is " *
                  "in-process libLLVM (`[link] fallback = false`). A PATH opt at a " *
                  "different major emits IR the JLL clang cannot parse. " *
                  "Set REPLIBUILD_LLVM_C_BIN to a matching bin, or leave fallback off."
        end
    end
    return name
end

# Module exports
export LLVMToolchain,
    get_toolchain,
    init_toolchain,
    llvm_cmd,
    with_llvm_env,
    get_tool,
    has_tool,
    get_library,
    get_include_flags,
    get_link_flags,
    run_tool,
    print_toolchain_info,
    verify_toolchain,
    get_jll_llvm_root,
    get_llvm_root,
    LLVM_JLL_AVAILABLE,
    c_toolchain_bin_dir,
    resolve_tool

end # module LLVMEnvironment
