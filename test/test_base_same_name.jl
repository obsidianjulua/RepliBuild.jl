#!/usr/bin/env julia
# test/test_base_same_name.jl — a base class named like another type of the
# module (GeneratorCpp's `_base_struct_key`). DWARF names a base by its bare
# name, so `mini::exception : std::exception` names its base `exception`, the
# key of the class itself (the toolchain's `exception` has no entry). Taken
# for the base, the class's `Managed` type converted to `Ptr{exception}` twice
# and the whole wrapper was refused. A base whose key is the class itself, or
# whose scope (`scope` on the base entry) is not its key's, is another type:
# no conversion to it, none of its members, a `wrap:` line naming it.
# Toolchain-free. test_base_same_name_live.jl builds, wraps and calls one.

using Test
using Libdl
using RepliBuild

const BSN_W = RepliBuild.Wrapper

# A C++ wrapper from synthetic metadata: `structs` as given, each class in
# `heap` made with `new` by one row (`_rb_new_<X>()`) and deleted by the
# build's `del<X>`. Returns the module's text and what the generator printed.
function _bsn_wrap(structs::Dict{String,Any}, heap::Vector{String})
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "basesamename"
    root = "$(escape_string(dir))"
    [wrap]
    language = "cpp"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    functions = Any[]
    deleters = Dict{String,Any}()
    for (i, cls) in enumerate(heap)
        push!(functions, Dict{String,Any}(
            "name" => "_rb_new_$cls", "mangled" => "_ZN14replibuild_new2n$(i - 1)Ev", "demangled" => "_rb_new_$cls",
            "class" => "", "is_method" => false, "is_vararg" => false, "is_noexcept" => true, "nounwind" => true,
            "exported" => true, "has_object_pointer" => false, "parameters" => Any[],
            "return_type" => Dict{String,Any}("c_type" => "$cls*", "julia_type" => "Ptr{$cls}", "size" => 8),
            "heap_constructor" => Dict{String,Any}("class" => cls, "omitted" => 0, "of" => "_ZN$(length(cls))$(cls)C4Ev")))
        deleters[cls] = "_ZN16replibuild_force3delI$(length(cls))$(cls)EEvPT_"
    end
    meta = Dict{String,Any}(
        "functions" => functions,
        "globals" => Dict{String,Any}(), "function_pointer_typedefs" => Dict{String,Any}(),
        "struct_definitions" => structs,
        "heap_constructors" => Dict{String,Any}("deleters" => deleters))
    libref = Sys.iswindows() ? Libdl.dlpath("msvcrt") :
             abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
    local res
    out = mktemp() do path, io
        redirect_stdout(io) do
            Test.collect_test_logs() do
                res = BSN_W.generate_introspective_module_cpp(cfg, libref, meta, "BaseSameName",
                                                              BSN_W.create_type_registry(cfg), false)
            end
        end
        close(io)
        read(path, String)
    end
    code = res isa AbstractString ? String(res) : String(first(res))
    return (code, out)
end

# A class entry: `byte_size` bytes, an `int` member at 8, scope `scope`, and
# `bases` (each `(type, scope)`, `nothing` for a base entry with no `scope`).
function _bsn_class(scope, bases...; size = 16, member = "id_")
    d = Dict{String,Any}("kind" => "class", "byte_size" => "0x" * string(size, base = 16),
        "scope" => scope, "scopes" => Any[scope],
        "members" => Any[Dict{String,Any}("name" => member, "c_type" => "int", "julia_type" => "Cint",
                                          "offset" => "0x8", "size" => 4)])
    entries = Any[]
    for (t, s) in bases
        e = Dict{String,Any}("type" => t, "offset" => 0, "virtual" => false, "accessibility" => "public")
        s === nothing || (e["scope"] = s)
        push!(entries, e)
    end
    isempty(entries) || (d["base_classes"] = entries)
    return d
end

# Every `unsafe_convert(::Type{Ptr{T}}, obj::<managed>)` the text defines, as `T`s.
_bsn_conversions(code, managed) =
    [m.captures[1] for m in eachmatch(Regex("unsafe_convert\\(::Type\\{Ptr\\{([^}]+)\\}\\}, obj::$managed\\)"), code)]

@testset "A base named like another type of the module" begin
    @testset "a base whose key is the class itself (mini::exception : std::exception)" begin
        for base_scope in ("std", nothing)      # metadata since the fix, and before it
            sd = Dict{String,Any}("exception" => _bsn_class("mini", ("exception", base_scope)))
            code, out = _bsn_wrap(sd, ["exception"])
            # One conversion to the class's own pointer: the base gave none.
            @test _bsn_conversions(code, "Managedexception") == ["exception", "Cvoid"]
            @test occursin("Managedexception(args...) = Managedexception(_rb_new_exception(args...))", code)
            # The guard that refused the wrapper is the generator's own check, run on the text.
            @test BSN_W._assert_no_duplicate_methods(code, "BaseSameName") === nothing
            @test occursin("wrap: 1 class(es) derive from a base named like another type of this module", out)
            @test occursin(base_scope === nothing ? "exception (base exception, another type of that name)" :
                                                    "exception (base std::exception)", out)
        end
    end

    @testset "a base named like an unrelated class of another scope" begin
        # lib::error : std::exception, and other::exception is a class of the
        # library: `exception` is a key, and not the base.
        sd = Dict{String,Any}(
            "error" => _bsn_class("lib", ("exception", "std")),
            "exception" => _bsn_class("other"; size = 12, member = "code"))
        code, out = _bsn_wrap(sd, ["error"])
        @test _bsn_conversions(code, "Managederror") == ["error", "Cvoid"]
        @test occursin("error (base std::exception)", out)
        # Nor are other::exception's members `error`'s: its struct has only its own.
        m = match(r"struct error\n(.*?)\nend"s, code)
        @test m !== nothing && !occursin("code", m.captures[1]) && occursin("id_", m.captures[1])
    end

    @testset "a base of the same scope is the base" begin
        # mini::derived : mini::base, the scope on the base entry and on the key agree.
        sd = Dict{String,Any}(
            "base" => _bsn_class("mini"; size = 12, member = "b"),
            "derived" => _bsn_class("mini", ("base", "mini"); member = "d"))
        code, out = _bsn_wrap(sd, ["derived"])
        @test _bsn_conversions(code, "Managedderived") == ["derived", "Cvoid", "base"]
        @test !occursin("derive from a base named like another type", out)
        # With no scope on the base entry (metadata before the fix) it is the base too.
        sd["derived"] = _bsn_class("mini", ("base", nothing); member = "d")
        code, _ = _bsn_wrap(sd, ["derived"])
        @test _bsn_conversions(code, "Managedderived") == ["derived", "Cvoid", "base"]
    end
end
