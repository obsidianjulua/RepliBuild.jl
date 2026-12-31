#!/usr/bin/env julia
# ClangJLBridge.jl - Integration with Clang.jl for automatic Julia binding generation
# Uses Clang.jl's Generators to create type-aware Julia wrappers from C++ headers

module ClangJLBridge

import ..PROJECT_ROOT
import ..ConfigurationManager: include_args

using Clang.Generators
using Clang
using TOML
using Dates

export generate_bindings_clangjl, extract_header_types,
       sanitize_module_name, add_replibuild_metadata,
       discover_headers, generate_from_config

"""
    generate_bindings_clangjl(config::Dict, lib_path::String, headers::Vector{String})

Generate Julia bindings using Clang.jl's generator.

# Arguments
- `config::Dict`: RepliBuild configuration dictionary (from TOML)
- `lib_path::String`: Path to compiled shared library
- `headers::Vector{String}`: List of header files to wrap

# Returns
- `String`: Path to generated Julia bindings file

# Examples
```julia
config = TOML.parsefile("replibuild.toml")
lib_path = "julia/libr_code.so"
headers = ["atom.h", "utils.h"]
bindings = generate_bindings_clangjl(config, lib_path, headers)
```
"""
function generate_bindings_clangjl(config::Dict, lib_path::String, headers::Vector{String})
    println("Generating Julia bindings with Clang.jl...")

    # Extract configuration
    project = get(config, "project", Dict())
    paths = get(config, "paths", Dict())
    compile = get(config, "compile", Dict())
    binding = get(config, "binding", Dict())

    project_name = get(project, "name", "MyProject")
    project_root = get(project, "root", ".")
    output_dir = get(paths, "output", "julia")
    include_dirs = get(compile, "include_dirs", String[])
    compile_flags = get(compile, "flags", String[])

    # Clang.jl specific settings
    use_ccall_macro = get(binding, "use_ccall_macro", false)
    add_doc_strings = get(binding, "add_doc_strings", true)
    use_julia_native_enum = get(binding, "use_julia_native_enum", true)
    print_using = get(binding, "print_using", false)

    # Sanitize module name (must be valid Julia identifier)
    module_name = sanitize_module_name(project_name)

    # Output file path
    output_file = joinpath(output_dir, "$(module_name).jl")

    # Create Clang.jl options
    options = Dict(
        "general" => Dict(
            "library_name" => basename(lib_path),
            "library_names" => Dict(module_name => lib_path),
            "output_file_path" => abspath(output_file),
            "module_name" => module_name,
            "print_using" => print_using,
            "print_time" => false,
        ),
        "codegen" => Dict(
            "use_ccall_macro" => use_ccall_macro,
            "use_julia_native_enum" => use_julia_native_enum,
            "add_doc_string" => add_doc_strings,
            "always_NUL_terminated_string" => false,
        )
    )

    # Build compiler arguments
    args = get_default_args()

    # Add include directories
    append!(args, include_args(include_dirs, get(compile, "late_include_dirs", String[])))

    # Add compile flags (but filter out incompatible ones)
    for flag in compile_flags
        # Skip flags that are C++-specific compilation options
        if !startswith(flag, "-O") && !startswith(flag, "-f") && !startswith(flag, "-W")
            push!(args, flag)
        end
    end

    # Ensure we parse as C++ if needed
    if !any(arg -> arg == "-xc++" || arg == "-std=c++", args)
        # Check if any header suggests C++
        is_cpp = any(h -> endswith(h, ".hpp") || endswith(h, ".hxx") || endswith(h, ".h++"), headers)
        if is_cpp || any(contains.(compile_flags, "c++"))
            push!(args, "-xc++")
        end
    end

    println("  Processing $(length(headers)) header files...")
    println("  Include dirs: $(length(include_dirs))")
    println("  Module name: $module_name")
    println("  Output: $output_file")

    try
        # Create Clang.jl context
        ctx = create_context(headers, args, options)

        # Build bindings
        build!(ctx)

        # Add custom header/footer if needed
        add_replibuild_metadata(output_file, module_name, lib_path, headers)

        println("  Generated: $output_file")

        return output_file

    catch e
        @error "Failed to generate bindings with Clang.jl" exception=(e, catch_backtrace())
        println("  Error: $e")
        return nothing
    end
end

"""
    sanitize_module_name(name::String) -> String

Convert a project name into a valid Julia module identifier.

# Examples
```julia
sanitize_module_name("r_code")      # "R_code"
sanitize_module_name("my-project")  # "My_project"
sanitize_module_name("123test")     # "Mod_123test"
```
"""
function sanitize_module_name(name::String)
    if isempty(name)
        return "GeneratedModule"
    end

    # Replace invalid characters with underscore
    clean = replace(name, r"[^a-zA-Z0-9_]" => "_")

    # Ensure it starts with a letter (uppercase)
    if !isempty(clean) && isletter(clean[1])
        clean = uppercase(clean[1]) * clean[2:end]
    else
        clean = "Mod_" * clean
    end

    return clean
end

"""
    add_replibuild_metadata(file_path::String, module_name::String, lib_path::String, headers::Vector{String})

Add RepliBuild metadata comments to the generated bindings file.
"""
function add_replibuild_metadata(file_path::String, module_name::String, lib_path::String, headers::Vector{String})
    if !isfile(file_path)
        return
    end

    # Read existing content
    content = read(file_path, String)

    # Create header comment
    header = """
    # Auto-generated Julia bindings by RepliBuild + Clang.jl
    # Generated: $(Dates.format(now(), "yyyy-mm-dd HH:MM:SS"))
    # Module: $module_name
    # Library: $(basename(lib_path))
    # Headers: $(join([basename(h) for h in headers], ", "))
    #
    # This file was generated automatically by RepliBuild using Clang.jl.
    # For more information: https://github.com/JuliaInterop/Clang.jl
    #
    # Original library: $(abspath(lib_path))
    #

    """

    # Prepend header
    write(file_path, header * content)
end

"""
    discover_headers(source_dir::String; recursive=true) -> Vector{String}

Discover header files in a directory.

# Arguments
- `source_dir::String`: Directory to search
- `recursive::Bool`: Whether to search recursively (default: true)

# Returns
- `Vector{String}`: List of absolute paths to header files
"""
function discover_headers(source_dir::String; recursive=true)
    headers = String[]

    if !isdir(source_dir)
        @warn "Source directory not found: $source_dir"
        return headers
    end

    walkfunc = recursive ? walkdir(source_dir) : [(source_dir, String[], readdir(source_dir))]

    for (root, dirs, files) in walkfunc
        # Skip common build/cache directories
        filter!(d -> !in(d, ["build", ".git", ".cache", "node_modules", "__pycache__", ".bridge_cache"]), dirs)

        for file in files
            ext = lowercase(splitext(file)[2])
            if ext in [".h", ".hpp", ".hxx", ".h++", ".hh"]
                push!(headers, abspath(joinpath(root, file)))
            end
        end
    end

    return headers
end

"""
    generate_from_config(config_file::String; lib_path::String="", headers::Vector{String}=String[])

Convenience function to generate bindings directly from RepliBuild config file.

# Arguments
- `config_file::String`: Path to replibuild.toml
- `lib_path::String`: Optional override for library path
- `headers::Vector{String}`: Optional override for header list

# Examples
```julia
generate_from_config("replibuild.toml")
generate_from_config("replibuild.toml", lib_path="custom/libfoo.so")
```
"""
function generate_from_config(config_file::String; lib_path::String="", headers::Vector{String}=String[])
    if !isfile(config_file)
        error("Config file not found: $config_file")
    end

    # Load config
    config = TOML.parsefile(config_file)

    # Determine library path
    if isempty(lib_path)
        project = get(config, "project", Dict())
        paths = get(config, "paths", Dict())
        project_name = get(project, "name", "MyProject")
        output_dir = get(paths, "output", "julia")
        lib_path = joinpath(output_dir, "lib$(lowercase(project_name)).so")
    end

    if !isfile(lib_path)
        error("Library not found: $lib_path\nCompile the project first with RepliBuild.compile()")
    end

    # Discover headers if not provided
    if isempty(headers)
        paths = get(config, "paths", Dict())
        source_dir = get(paths, "source", "src")
        include_paths = get(paths, "include", String[])

        # Search source directory
        headers = discover_headers(source_dir, recursive=false)

        # Search include directories
        for inc_dir in include_paths
            append!(headers, discover_headers(inc_dir, recursive=false))
        end

        if isempty(headers)
            @warn "No headers found. Searching recursively..."
            headers = discover_headers(source_dir, recursive=true)
        end

        println("  Found $(length(headers)) headers")
    end

    if isempty(headers)
        error("No header files found. Please specify headers explicitly.")
    end

    return generate_bindings_clangjl(config, lib_path, headers)
end

"""
    extract_header_types(headers::Vector{String}, include_dirs::Vector{String}; late = String[], language = :cpp) -> Dict

Extract supplementary type information from C/C++ headers using Clang.jl.

This function complements DWARF extraction by finding types that may be
optimized away (unused enums, constants, etc.). `language` is the project's
(`[wrap] language`): a C project's headers are parsed as C.

# Returns
Dictionary with:
- `enums`: Dict{String, Vector{Tuple{String,Int}}} - enum name => [(member, value), ...]
- `anon_enum_constants`: Vector{Tuple{String,String,Int128}} - the constants of
  the anonymous enums (`enum { A, B = 4 };`), as (name, Julia type, value), in
  declaration order: `Cint` when every value of the enum fits one, else the
  integer type the compiler gives the enum
- `constants`: Dict{String, Any} - #define constants
- `typedefs`: Dict{String, String} - typedef mappings
- `structs`: Vector{String} - struct names found in headers
- `function_pointers`: Dict{String, Dict} - function pointer typedef signatures
"""
function extract_header_types(headers::Vector{String}, include_dirs::Vector=String[]; late::Vector=String[],
                              language::Symbol=:cpp)
    if isempty(headers)
        return Dict(
            "enums" => Dict{String,Vector{Tuple{String,Int}}}(),
            "anon_enum_constants" => Tuple{String,String,Int128}[],
            "constants" => Dict{String,Any}(),
            "typedefs" => Dict{String,String}(),
            "structs" => String[],
            "function_pointers" => Dict{String,Dict}()
        )
    end


    result = Dict(
        "enums" => Dict{String,Vector{Tuple{String,Int}}}(),
        "anon_enum_constants" => Tuple{String,String,Int128}[],
        "constants" => Dict{String,Any}(),
        "typedefs" => Dict{String,String}(),
        "structs" => String[],
        "function_pointers" => Dict{String,Dict}()
    )

    # ── Enum extraction via Clang.jl AST (accurate, ignores comments) ──
    _extract_enums_via_ast!(result, headers, include_dirs; late, language)

    # ── Struct / function-pointer / typedef extraction (regex, works fine) ──
    for header in headers
        if !isfile(header)
            continue
        end

        try
            content = read(header, String)

            # Extract struct names (for completeness)
            struct_pattern = r"struct\s+(\w+)\s*\{"
            for m in eachmatch(struct_pattern, content)
                struct_name = m.captures[1]
                if !in(struct_name, result["structs"])
                    push!(result["structs"], struct_name)
                end
            end

            # Extract function pointer typedefs
            # Pattern: typedef return_type (*TypeName)(param1, param2, ...);
            # Example: typedef void (*TransformCallback)(const Transform* transform);
            fp_typedef_pattern = r"typedef\s+([\w\s\*]+?)\s*\(\s*\*\s*(\w+)\s*\)\s*\(([^)]*)\)\s*;"s
            for m in eachmatch(fp_typedef_pattern, content)
                return_type = strip(m.captures[1])
                typedef_name = m.captures[2]
                params_str = strip(m.captures[3])

                # Parse parameters
                params = String[]
                if !isempty(params_str)
                    for param in split(params_str, ",")
                        param_cleaned = strip(param)
                        # Extract just the type (remove parameter name if present)
                        # Match: "const Type* name" -> "const Type*"
                        type_match = match(r"^((?:const\s+)?[\w\s]+[\*&]*)", param_cleaned)
                        if !isnothing(type_match)
                            push!(params, strip(type_match.captures[1]))
                        else
                            push!(params, param_cleaned)
                        end
                    end
                end

                result["function_pointers"][typedef_name] = Dict(
                    "return_type" => return_type,
                    "parameters" => params,
                    "signature" => "$(return_type) (*)($(params_str))"
                )
            end

        catch e
            @warn "Failed to parse header: $header" exception=e
        end
    end

    return result
end

"""
Extract enum definitions from C and C++ headers using Clang.jl's AST parser.
Correctly ignores comments, handles enum class, hex/octal/binary values, and namespaces.

`language` (`:c` or `:cpp`) is the project's, never read off a file's name. A C
project's header is parsed as C: C++ has no `_Bool` and no `restrict`, and
`class` is a word of its own there. One that is not C by itself (it uses `bool`
and leaves `<stdbool.h>` to its includer) is then tried as C++, as every header
was up to 5.1.0. A header that parses as neither gives nothing, and a `wrap:` line
names it with the first error of the project's own language
(`_report_unread_headers`).

Runs in a subprocess to isolate libclang from the parent process's LLVM state.
clang_visitChildren can segfault when libclang's internal TU state is corrupted
(observed when build() and wrap() share a process), and signals can't be caught
by Julia's try/catch.
"""
function _extract_enums_via_ast!(result::Dict, headers::Vector{String}, include_dirs::Vector; late::Vector=String[],
                                  language::Symbol=:cpp)
    isempty(headers) && return

    # Serialize the extraction to a subprocess to isolate libclang crashes.
    # The subprocess writes JSON to stdout; if it crashes, we get nothing and fall back.
    script = """
    using Clang
    using Clang.Generators

    headers = $(repr(headers))
    include_dirs = $(repr(Vector{String}(include_dirs)))

    # The project's own language first; the standards are stated, so neither
    # follows the default of the libclang this Julia has.
    languages = $(language == :c ? "[[\"-xc\", \"-std=gnu17\"], [\"-xc++\", \"-std=c++17\"]]" : "[[\"-xc++\", \"-std=c++17\"]]")
    flags = String[]
    append!(flags, $(repr(include_args(map(abspath, include_dirs), map(abspath, late)))))

    try
        libclang_dir = dirname(dirname(Clang.LibClang.libclang))
        clang_lib_dir = joinpath(libclang_dir, "lib", "clang")
        if isdir(clang_lib_dir)
            for ver_dir in readdir(clang_lib_dir, join=true)
                inc = joinpath(ver_dir, "include")
                if isdir(inc)
                    push!(flags, "-isystem", inc)
                    break
                end
            end
        end
    catch; end

    # Only enums declared under the project's own headers count. A header that
    # includes <system_error> or <charconv> brings libstdc++'s enums into the
    # translation unit, and which ones depends on the libclang Clang.jl ships
    # for this Julia (18 on 1.12, 20 on 1.13): pugixml wrapped with `errc` on
    # 1.13 and without it on 1.12. The scope is the directory of every header
    # named plus every include dir, normalised; a declaration elsewhere is not
    # this library's.
    scope = String[]
    for h in headers
        push!(scope, normpath(dirname(abspath(h))))
    end
    for d in include_dirs
        push!(scope, normpath(abspath(d)))
    end
    unique!(scope)
    _norm(p) = Sys.iswindows() ? lowercase(normpath(p)) : normpath(p)
    scope = map(_norm, scope)
    sep = Base.Filesystem.path_separator
    in_scope(path) = (isempty(path) && return false;
                      p = _norm(path);
                      any(d -> p == d || startswith(p, d * sep), scope))

    # An enumerator's value, read signed or unsigned as its enum's integer
    # type is (the canonical type: `enum : uint8_t` names a typedef).
    # `Clang.value` takes the signedness from the constant's own type, which is
    # the enum, and reads a negative enumerator of a plain `int` enum as
    # unsigned: `-1` came back as 4294967295 (2026-12-06).
    signed_kinds = (Clang.CXType_Bool, Clang.CXType_Char_S, Clang.CXType_SChar, Clang.CXType_Short,
                    Clang.CXType_Int, Clang.CXType_Long, Clang.CXType_LongLong, Clang.CXType_Int128)
    int_kind(decl) = Clang.kind(Clang.getCanonicalType(Clang.getEnumDeclIntegerType(decl)))
    enum_value(decl, ec) = int_kind(decl) in signed_kinds ?
        Clang.LibClang.clang_getEnumConstantDeclValue(ec) :
        Clang.LibClang.clang_getEnumConstantDeclUnsignedValue(ec)

    # The Julia name of an enum's integer type, by its canonical kind.
    julia_int = Dict(Clang.CXType_Bool => "Bool", Clang.CXType_Char_S => "Cchar",
                     Clang.CXType_Char_U => "Cchar", Clang.CXType_SChar => "Int8",
                     Clang.CXType_UChar => "Cuchar", Clang.CXType_Short => "Cshort",
                     Clang.CXType_UShort => "Cushort", Clang.CXType_Int => "Cint",
                     Clang.CXType_UInt => "Cuint", Clang.CXType_Long => "Clong",
                     Clang.CXType_ULong => "Culong", Clang.CXType_LongLong => "Clonglong",
                     Clang.CXType_ULongLong => "Culonglong", Clang.CXType_Int128 => "Int128",
                     Clang.CXType_UInt128 => "UInt128")

    enums = Dict{String,Vector{Tuple{String,Int}}}()
    # An anonymous enum's constants, in declaration order: (name, type, value).
    anon = Tuple{String,String,String}[]
    anon_seen = Set{String}()
    idx = Clang.Index()

    # The first error of a translation unit, as clang prints it, or nothing.
    function first_error(tu)
        for i in 0:(Clang.LibClang.clang_getNumDiagnostics(tu.ptr) - 1)
            diag = Clang.LibClang.clang_getDiagnostic(tu.ptr, i)
            severity = Clang.LibClang.clang_getDiagnosticSeverity(diag)
            str = Clang.LibClang.clang_formatDiagnostic(diag, Clang.LibClang.clang_defaultDiagnosticDisplayOptions())
            text = unsafe_string(Clang.LibClang.clang_getCString(str))
            Clang.LibClang.clang_disposeString(str)
            Clang.LibClang.clang_disposeDiagnostic(diag)
            severity >= Clang.LibClang.CXDiagnostic_Error && return text
        end
        return nothing
    end
    # (header, why nothing was read from it)
    unread = Tuple{String,String}[]
    oneline(s) = join(split(s), ' ')
    # Every file a header that was read brought in: its enums were walked there,
    # so one of these that does not parse by itself is missing nothing.
    walked = Set{String}()
    function note_file(file, _, _, _)
        str = Clang.LibClang.clang_getFileName(file)
        p = Clang.LibClang.clang_getCString(str)
        p == C_NULL || push!(walked, _norm(abspath(unsafe_string(p))))
        Clang.LibClang.clang_disposeString(str)
        return nothing
    end
    note_file_c = @cfunction(note_file, Cvoid, (Ptr{Cvoid}, Ptr{Cvoid}, Cuint, Ptr{Cvoid}))

    for header in headers
        isfile(header) || continue
        try
            tu = nothing
            why = nothing
            for language in languages
                tu = Clang.parse_header(idx, header, vcat(language, flags))
                err = first_error(tu)
                err === nothing && (why = nothing; break)
                why === nothing && (why = err)
            end
            if why !== nothing
                push!(unread, (header, oneline(why)))
                continue
            end
            root = Clang.getTranslationUnitCursor(tu)

            # Inline walk (`_walk_enums!` below is not called; this one also
            # keeps anonymous enums' constants)
            function walk!(enums, cursor)
                for child in Clang.children(cursor)
                    k = Clang.kind(child)
                    if k == Clang.CXCursor_EnumDecl
                        in_scope(Clang.get_filename(child)) || continue
                        # An anonymous enum (`enum { A, B = 4 };`) declares
                        # constants and no type: they are kept apart. Each is a
                        # `Cint`, the type C gives an enumeration constant,
                        # when every value of its enum fits one; else the
                        # integer type the compiler gives the enum. That type
                        # is a host's choice (`unsigned int` on Linux for an
                        # all-positive enum, `int` on Windows), so one header
                        # would give `Cuint` here and `Cint` there. A typedef'd
                        # one is spelled by its typedef and is not anonymous.
                        if Clang.LibClang.clang_Cursor_isAnonymous(child) != 0
                            consts = Tuple{String,Any}[]
                            for ec in Clang.children(child)
                                Clang.kind(ec) == Clang.CXCursor_EnumConstantDecl || continue
                                push!(consts, (Clang.spelling(ec), enum_value(child, ec)))
                            end
                            jt = all(c -> typemin(Int32) <= c[2] <= typemax(Int32), consts) ? "Cint" :
                                 get(julia_int, int_kind(child), nothing)
                            jt === nothing && continue
                            for (n, v) in consts
                                n in anon_seen && continue
                                push!(anon_seen, n)
                                push!(anon, (n, jt, string(v)))
                            end
                            continue
                        end
                        enum_name = Clang.spelling(child)
                        (isempty(enum_name) || startswith(enum_name, "(") || !occursin(r"^[A-Za-z_]\\w*\$", enum_name)) && continue
                        haskey(enums, enum_name) && continue
                        members = Tuple{String,Int}[]
                        for ec in Clang.children(child)
                            Clang.kind(ec) == Clang.CXCursor_EnumConstantDecl || continue
                            push!(members, (Clang.spelling(ec), Int(enum_value(child, ec))))
                        end
                        !isempty(members) && (enums[enum_name] = members)
                    elseif k == Clang.CXCursor_Namespace || k == Clang.CXCursor_LinkageSpec
                        walk!(enums, child)
                    end
                end
            end
            walk!(enums, root)
            Clang.LibClang.clang_getInclusions(tu.ptr, note_file_c, C_NULL)
        catch e
            push!(unread, (header, oneline(first(sprint(showerror, e), 300))))
        end
    end

    # Output line-based format: ENUM\tname\tMEMBER\tvalue per line
    for (k, v) in enums
        for (m, val) in v
            println("ENUM\t\$(k)\t\$(m)\t\$(val)")
        end
    end
    # ...and ANON\ttype\tname\tvalue per anonymous enum constant, in order.
    for (n, jt, val) in anon
        println("ANON\t\$(jt)\t\$(n)\t\$(val)")
    end
    # ...and UNREAD\theader\treason per header nothing was read from.
    for (h, why) in unread
        _norm(abspath(h)) in walked && continue
        println("UNREAD\t\$(h)\t\$(why)")
    end
    """

    project_dir = PROJECT_ROOT
    cmd = `$(Base.julia_cmd()) --project=$(project_dir) -e $(script)`

    try
        output = read(pipeline(cmd, stderr=devnull), String)
        isempty(strip(output)) && return

        # Parse line-based format: ENUM\tname\tMEMBER\tvalue
        unread = Tuple{String,String}[]
        for line in split(output, '\n')
            parts = split(line, '\t')
            if length(parts) == 3 && parts[1] == "UNREAD"
                push!(unread, (String(parts[2]), String(parts[3])))
                continue
            end
            if length(parts) == 4 && parts[1] == "ANON"
                # A value may not fit `Int64` (an unsigned 64-bit enum's).
                push!(result["anon_enum_constants"],
                      (String(parts[3]), String(parts[2]), parse(Int128, parts[4])))
                continue
            end
            length(parts) == 4 && parts[1] == "ENUM" || continue
            enum_name = String(parts[2])
            member_name = String(parts[3])
            member_value = parse(Int, parts[4])
            if !haskey(result["enums"], enum_name)
                result["enums"][enum_name] = Tuple{String,Int}[]
            end
            push!(result["enums"][enum_name], (member_name, member_value))
        end
        _report_unread_headers(unread)
    catch e
        # Not the exception itself: a failed process prints its whole script.
        why = e isa ProcessFailedException ? "exit code $(e.procs[1].exitcode), signal $(e.procs[1].termsignal)" :
              first(sprint(showerror, e), 300)
        @warn "wrap: the headers were not read, so an enum or a constant that only a header has " *
              "is missing from the wrapper: the process that reads them failed ($why)."
    end
end

"""
    _report_unread_headers(unread)

One `wrap:` line for the headers the enum walk read nothing from (`(header, first
error)`): what only such a header has, an enum no function uses or an anonymous
enum's constants, is not in the wrapper. Headers stopped by one error are named
together (curl's `lib/` has 150 that need its configured `curl_setup.h`), at most
eight of them, and at most five errors are written out.
"""
function _report_unread_headers(unread::AbstractVector)
    isempty(unread) && return
    reasons = unique(String[why for (_, why) in unread])
    some(names, n) = join(first(names, n), ", ") * (length(names) > n ? " and $(length(names) - n) more" : "")
    lines = String[let names = String[basename(h) for (h, w) in unread if w == why]
                       "\n  $(some(names, 8)): $why"
                   end for why in first(reasons, 5)]
    left = count(u -> !(u[2] in first(reasons, 5)), unread)
    @warn "wrap: $(length(unread)) header(s) could not be read by themselves; an enum or a " *
          "constant that only such a header has is missing from the wrapper:" * join(lines) *
          (left == 0 ? "" : "\n  and $left more, stopped by other errors")
    return
end

"""
Recursively walk the Clang AST to find enum declarations, descending into namespaces.
"""
function _walk_enums!(enums::Dict{String,Vector{Tuple{String,Int}}}, cursor)
    for child in Clang.children(cursor)
        k = Clang.kind(child)

        if k == Clang.CXCursor_EnumDecl
            enum_name = Clang.spelling(child)
            # Skip anonymous/unnamed enums (Clang may return descriptive names like
            # "(unnamed enum at ...)" or "(anonymous enum at ...)" for these)
            # Also skip names with special characters that aren't valid identifiers
            if isempty(enum_name) || startswith(enum_name, "(") || !occursin(r"^[A-Za-z_]\w*$", enum_name)
                continue
            end
            if haskey(enums, enum_name)
                continue  # already extracted from another header
            end

            members = Tuple{String,Int}[]
            for ec in Clang.children(child)
                if Clang.kind(ec) == Clang.CXCursor_EnumConstantDecl
                    member_name = Clang.spelling(ec)
                    member_value = Int(Clang.value(ec))
                    push!(members, (member_name, member_value))
                end
            end

            if !isempty(members)
                enums[enum_name] = members
            end

        elseif k == Clang.CXCursor_Namespace || k == Clang.CXCursor_LinkageSpec
            _walk_enums!(enums, child)
        end
    end
end

end # module ClangJLBridge
