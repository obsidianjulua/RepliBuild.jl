# The layout of a generated wrapper's text (2026-12-06; the lua and cjson
# audits of 2026-12-05). Whitespace and comments only: none of this changes
# what a wrapper does, and the pull request that made it shows the parsed code
# of 13 wrappers is the same before and after. These tests keep the text from
# drifting back:
#
#   * `__init__` is written at one indentation (`_init_function`): it had four
#     levels, and its last line left trailing spaces the next section's banner
#     was written after;
#   * a byte blob's `getproperty` branches are indented in the function body
#     (they were at column 0, in both generators);
#   * no "Forward Declarations" banner with nothing under it.
#
# Toolchain-free: both generators run on metadata written here.

using Test
using Libdl
using RepliBuild

const WTL_W = RepliBuild.Wrapper
const WTL_CM = RepliBuild.ConfigurationManager

wtl_member(name, jt, ct, off, size) = Dict{String,Any}(
    "name" => name, "julia_type" => jt, "c_type" => ct, "offset" => off, "size" => size)

function wtl_generate(lang; opaque::Bool, docs::Bool = false, ld::Bool = false)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "wtl$lang"
    root = "$(escape_string(dir))"
    [wrap]
    language = "$lang"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    cfg = WTL_CM.load_config(joinpath(dir, "replibuild.toml"))
    # A struct whose members natural alignment cannot place (a byte blob).
    P = Dict{String,Any}("kind" => "struct", "byte_size" => "0x5", "members" => Any[
        wtl_member("tag", "Cchar", "char", "0x0", 1),
        wtl_member("value", "Cint", "int", "0x1", 4)])
    if ld        # and a member no accessor can load
        push!(P["members"], wtl_member("ld", "Any", "long double", "0x5", 16))
        P["byte_size"] = "0x15"
    end
    params = Any[Dict{String,Any}("name" => "p", "c_type" => "const P *", "julia_type" => "Ptr{P}")]
    opaque && push!(params, Dict{String,Any}("name" => "h", "c_type" => "Handle *", "julia_type" => "Ptr{Handle}"))
    fn = Dict{String,Any}(
        "name" => "use", "mangled" => lang == "c" ? "use" : "_Z3usePK1P", "demangled" => "use", "class" => "",
        "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true,
        "exported" => true, "parameters" => params,
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint", "size" => 4))
    none = Dict{String,Any}(
        "name" => "count_things", "mangled" => lang == "c" ? "count_things" : "_Z12count_thingsv",
        "demangled" => "count_things()", "class" => "",
        "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true,
        "exported" => true, "parameters" => Any[],
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint", "size" => 4))
    meta = Dict{String,Any}(
        "functions" => Any[fn, none], "globals" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}("P" => P),
        "function_pointer_typedefs" => Dict{String,Any}())
    libref = Sys.iswindows() ? Libdl.dlpath("msvcrt") :
             abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    gen = lang == "c" ? WTL_W.generate_introspective_module_c : WTL_W.generate_introspective_module_cpp
    res = gen(cfg, libref, meta, lang == "c" ? "WtlC" : "WtlCpp", WTL_W.create_type_registry(cfg), docs)
    return res isa AbstractString ? String(res) : String(first(res))
end

# The lines of the function the text defines under `head`, through its `end`.
function wtl_function(text, head)
    lines = split(text, '\n')
    i = findfirst(l -> startswith(l, head), lines)
    i === nothing && return String[]
    j = findnext(==("end"), lines, i)
    return lines[i:j]
end

@testset "wrapper text layout: $lang" for lang in ("c", "cpp")
    text = wtl_generate(lang; opaque = false)

    @testset "__init__ at one indentation" begin
        init = wtl_function(text, "function __init__()")
        @test length(init) > 4
        body = filter(!isempty, init[2:end-1])
        # Every body line is indented by a multiple of four, at least four.
        @test all(l -> (n = length(l) - length(lstrip(l)); n >= 4 && n % 4 == 0), body)
        @test any(l -> l == "    _check_build_identity()", body)
        @test any(l -> l == "    # Unbuffer C stdout so printf output appears immediately in the REPL", body)
        # Nothing after it on its last line, and the next banner at column 0.
        @test occursin("\nend\n\n# =============================================================================\n# Compilation Metadata", text)
    end

    @testset "no banner over nothing" begin
        # `P` is a pointer parameter's type and is defined, so nothing is
        # forward-declared: no banner.
        @test !occursin("Forward Declarations", text)
        # A type with no definition is declared under the banner.
        with = wtl_generate(lang; opaque = true)
        @test occursin(r"# Forward Declarations[^\n]*\n# =+\n\nstruct Handle <: RepliBuild\.NoLayout\.Record; [^\n]*; end\n", with)
    end

    @testset "blob accessors in the function body" begin
        get = wtl_function(text, "function Base.getproperty(x::P, s::Symbol)")
        @test length(get) > 3
        @test all(l -> isempty(l) || startswith(l, "    "), get[2:end-1])
        @test "    if s === :value" in get
    end

    parsed = Meta.parseall(text)
    @test !any(ex -> ex isa Expr && ex.head in (:error, :incomplete), parsed.args)
end

@testset "_column0 and _init_function" begin
    @test WTL_W._column0("        a\n\n            b\n        c\n") == "a\n\n    b\nc"
    @test WTL_W._column0("   \n") == ""
    @test WTL_W._init_function(["        x = 1\n", "", "y()\nif z\n    w()\nend"]) ==
          "function __init__()\n    x = 1\n    y()\n    if z\n        w()\n    end\nend\n"
end

# Two notes of the audits' that change a docstring or a comment, so the parsed
# code by its docstrings: no `# Arguments` heading over nothing, and a byte
# blob's comment names a member it has no accessor for.
@testset "docstrings and comments: $lang" for lang in ("c", "cpp")
    text = wtl_generate(lang; opaque = false, docs = true, ld = true)
    doc_of(name) = (m = match(Regex("\"\"\"\\n    $(name)\\(.*?\"\"\"", "s"), text); m === nothing ? "" : m.match)
    none = doc_of("count_things")
    @test occursin("Wrapper for `count_things()`", none)
    @test !occursin("# Arguments", none)
    @test occursin("Wrapper for `count_things()`\n\n# Returns\n", none)
    use = doc_of("use")
    @test occursin("# Arguments\n- `p::", use)
    @test occursin(r"\n\n# Returns\n"s, use)

    header = lang == "c" ? "# C struct: P (3 members, byte blob for ABI safety)" :
                           "# C++ struct: P (3 members, byte blob for ABI safety)"
    @test occursin(header * "\n# Left out, no accessor: ld\nstruct P\n", text)
    # ...and a blob whose members all have one says nothing more.
    plain = wtl_generate(lang; opaque = false)
    @test !occursin("Left out", plain)
    @test occursin(replace(header, "3 members" => "2 members") * "\nstruct P\n", plain)
end
