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

function wtl_generate(lang; opaque::Bool)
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
    params = Any[Dict{String,Any}("name" => "p", "c_type" => "const P *", "julia_type" => "Ptr{P}")]
    opaque && push!(params, Dict{String,Any}("name" => "h", "c_type" => "Handle *", "julia_type" => "Ptr{Handle}"))
    fn = Dict{String,Any}(
        "name" => "use", "mangled" => lang == "c" ? "use" : "_Z3usePK1P", "demangled" => "use", "class" => "",
        "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true,
        "exported" => true, "parameters" => params,
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint", "size" => 4))
    meta = Dict{String,Any}(
        "functions" => Any[fn], "globals" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}("P" => P),
        "function_pointer_typedefs" => Dict{String,Any}())
    libref = Sys.iswindows() ? Libdl.dlpath("msvcrt") :
             abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    gen = lang == "c" ? WTL_W.generate_introspective_module_c : WTL_W.generate_introspective_module_cpp
    res = gen(cfg, libref, meta, lang == "c" ? "WtlC" : "WtlCpp", WTL_W.create_type_registry(cfg), false)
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
        @test occursin(r"# Forward Declarations[^\n]*\n# =+\n\nstruct Handle end\n", with)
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
