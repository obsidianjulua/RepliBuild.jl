# =============================================================================
# A parameter's name is one its function can be written with (2026-11-28)
#
# A wrapper's function is written with the library's own parameter names, and
# inside that function the name means the argument. Legal C that broke it,
# found by abi_fuzz's identifier mode (39 of 60 C units; registered 4.6.0 the
# same):
#
#   int f(int ccall);          the wrapper did not load: "ccall" is not a valid
#                              function argument name
#   int f(int _, int __);      it did not load: all-underscore identifiers are
#                              write-only
#   int f(int Base);           it loaded, and `Base.unsafe_convert(…)` in the
#                              body read the argument: a FieldError at the call
#   int f(int Ptr);            `Ptr{Cvoid}` in the body's own ccall
#   int f(int LIBRARY_PATH);   the library every ccall names
#   int C::f(int obj);         a method proxy's receiver is `obj`: two
#                              arguments of one name, and the module did not load
#
# `Wrapper._argument_name` is the one derivation, asked by both generators'
# function loops, the varargs path, and the C++ factory constructors and
# method proxies. It asks Julia and keeps no list of words. A name that reads
# as its argument is kept byte for byte: `count`, `size`, `read`, `error`, and
# `in`, `where` and `isa` too, which Julia reads between two values and which
# are arguments like any other (curl, libwebp and zlib have an `in`, pcre2 a
# `where`).
#
# No compiler: the rule, and the wrapper text of both generators for made-up
# metadata. test_argument_names_live.jl calls a library.
# =============================================================================

using Test
using RepliBuild
using Libdl

const _AN_W = RepliBuild.Wrapper

_an_libref() = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))

function _an_config(lang)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "argnames$lang"
    root = "$(escape_string(dir))"
    [link]
    enable_lto = false
    [wrap]
    language = "$lang"
    [types]
    strictness = "warn"
    allow_unknown_structs = true
    [cache]
    enabled = false
    """)
    return RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
end

_an_p(name, c = "int", j = "Cint") = Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => j)
function _an_func(name, params; ret = ("int", "Cint"), mangled = name, class = "", method = false,
                  noexcept = true, nounwind = true)
    Dict{String,Any}("name" => name, "mangled" => mangled, "demangled" => name,
                     "class" => class, "is_method" => method, "is_vararg" => false,
                     "is_noexcept" => noexcept, "nounwind" => nounwind, "exported" => true,
                     "has_object_pointer" => nothing,
                     "parameters" => Any[p isa Dict ? p : _an_p(p...) for p in params],
                     "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))
end

# The argument names of every method of `name` the text defines, read off the
# parsed text (never off a regex of the signature).
function _an_signatures(text::AbstractString, name::AbstractString)
    out = Vector{Vector{String}}()
    argname(a::Symbol) = String(a)
    argname(a::Expr) = a.head in (:(::), :kw, :(...)) && !isempty(a.args) ? argname(a.args[1]) : ""
    argname(_) = ""
    visit(e) = begin
        e isa Expr || return
        e.head === :macrocall && return visit(e.args[end])
        if e.head === :function && e.args[1] isa Expr
            sig = e.args[1]
            sig.head === :(::) && (sig = sig.args[1])
            sig.head === :where && (sig = sig.args[1])
            if sig isa Expr && sig.head === :call && sig.args[1] === Symbol(name)
                push!(out, String[argname(a) for a in sig.args[2:end]])
            end
        end
        e.head in (:module, :block, :toplevel) && foreach(visit, e.args)
    end
    visit(Meta.parseall(String(text)))
    return out
end

# Every function the text defines is one Julia lowers: what `using` does to it.
function _an_lowering_errors(text::AbstractString)
    errs = String[]
    visit(e) = begin
        e isa Expr || return
        if e.head === :macrocall
            visit(e.args[end])
        elseif e.head === :function
            low = Meta.lower(Main, e)
            (low isa Expr && low.head === :error) && push!(errs, string(low.args[1]))
        elseif e.head in (:module, :block, :toplevel)
            foreach(visit, e.args)
        end
    end
    visit(Meta.parseall(String(text)))
    return errs
end

@testset "A parameter's name is one its function can be written with" begin

    @testset "what Julia says about a name" begin
        reads(n) = _AN_W._argument_reads_as_itself(n)
        # Ordinary names, and functions of Base: a body calls those as `Base.f`.
        for n in ("x", "count", "size", "length", "read", "write", "get", "error", "string", "min", "max",
                  "data", "this", "mod", "type", "eval", "include", "convert", "p1", "_x", "x_")
            @test (n, reads(n)) == (n, true)
        end
        # Not an argument's name at all.
        for n in ("ccall", "cglobal", "_", "__", "___", "end", "function", "baremodule", "let", "global", "")
            @test (n, reads(n)) == (n, false)
        end
        # A word Julia reads between two values is an argument like any
        # other: no body written for a library's function uses one that way.
        for n in ("isa", "in", "where")
            @test (n, reads(n)) == (n, true)
        end
        # A type, a module or a constant a body names bare.
        for n in ("Ptr", "Ref", "Cint", "Cvoid", "Cstring", "UInt8", "NTuple", "Tuple", "Any", "String", "Int",
                  "Base", "Core", "Main", "GC", "C_NULL", "nothing")
            @test (n, reads(n)) == (n, false)
        end
        # The wrapper's own names.
        for n in ("RepliBuild", "LIBRARY_PATH")
            @test (n, reads(n)) == (n, false)
        end
        # Asked once per name.
        @test haskey(_AN_W._ARGUMENT_NAME_VERDICTS, "ccall") && haskey(_AN_W._ARGUMENT_NAME_VERDICTS, "count")
    end

    @testset "the name a parameter is written with" begin
        name(n, i = 3; kw...) = _AN_W._argument_name(n, i; kw...)
        # Kept byte for byte wherever it can be.
        for n in ("x", "count", "size", "read", "error", "ctx", "pEngine", "L", "end_", "in", "where", "isa",
                  "obj", "handle", "finalizer")
            @test name(n) == n
        end
        # No name, or an all-underscore one: its position.
        @test name("") == "arg3" && name("_") == "arg3" && name("__", 1) == "arg1"
        # Not readable as the argument: one underscore more.
        for (n, want) in ("ccall" => "ccall_", "cglobal" => "cglobal_", "Ptr" => "Ptr_", "Cint" => "Cint_",
                          "Base" => "Base_", "Core" => "Core_", "GC" => "GC_", "RepliBuild" => "RepliBuild_",
                          "LIBRARY_PATH" => "LIBRARY_PATH_",
                          "C_NULL" => "C_NULL_", "baremodule" => "baremodule_", "String" => "String_")
            @test (n, name(n)) == (n, want)
            @test _AN_W._argument_reads_as_itself(want)
        end
        # Already taken by an earlier parameter, or a type the function's own call names: as before.
        @test name("x", 2; taken = ["x"]) == "x_2"
        @test name("state", 1; avoid = Set(["state"])) == "state_1"
        @test name("Ptr", 2; taken = ["Ptr_"]) == "Ptr__2"
        @test name("_", 2; taken = ["arg2"]) == "arg2_2"
        @test name("x", 2; taken = ["y"], avoid = Set(["z"])) == "x"
        # What only the caller knows its body is written with.
        @test name("obj", 2; avoid = ("obj", "Meter_take")) == "obj_2"
        @test name("finalizer", 1; avoid = ("make_meter", "finalizer")) == "finalizer_1"
    end

    odd = ["ccall", "cglobal", "_", "__", "Ptr", "Cint", "Base", "RepliBuild", "LIBRARY_PATH", "GC"]
    odd_want = ["ccall_", "cglobal_", "arg3", "arg4", "Ptr_", "Cint_", "Base_", "RepliBuild_", "LIBRARY_PATH_", "GC_"]
    plain = ["count", "size", "read", "get", "error", "in", "where", "isa"]

    @testset "the C generator" begin
        cfg = _an_config("c")
        meta = Dict{String,Any}(
            "functions" => Any[
                _an_func("odd_names", [(n,) for n in odd]),
                _an_func("plain_names", [(n,) for n in plain]),
                # A parameter named like its own type keeps the rule it had.
                _an_func("state_get", [("state", "state*", "Ptr{state}")]),
                # A C string goes through a conversion bound to `<name>_c`.
                _an_func("echo", [("String", "const char*", "Ptr{UInt8}"), ("Cstring", "int", "Cint")];
                         ret = ("const char*", "Cstring")),
                _an_func("twice", [("x",), ("x",)]),
            ],
            "struct_definitions" => Dict{String,Any}(
                "state" => Dict{String,Any}("kind" => "struct", "byte_size" => "0x4",
                    "members" => Any[Dict{String,Any}("name" => "v", "c_type" => "int", "julia_type" => "Cint",
                                                      "offset" => "0x0", "size" => 4)])),
            "globals" => Dict{String,Any}())
        code = _AN_W.generate_introspective_module_c(cfg, _an_libref(), meta, "ArgNamesC",
                                                     _AN_W.create_type_registry(cfg), true; abi = :sysv)
        @test _an_signatures(code, "odd_names") == [odd_want]
        @test _an_signatures(code, "plain_names") == [plain]              # byte for byte
        @test _an_signatures(code, "state_get") == [["state_1"]]
        @test _an_signatures(code, "twice") == [["x", "x_2"]]
        echo = _an_signatures(code, "echo")
        @test !isempty(echo) && all(==(["String_", "Cstring_"]), echo)    # the policy pair, both written the same
        # The body passes the arguments, under the names the signature has.
        body = let i = findfirst("function odd_names(", code); code[first(i):first(findnext("\nend", code, first(i)))] end
        @test occursin("LIBRARY_PATH)", body)                             # the library, not the argument
        for n in odd_want
            @test (n, occursin(Regex("\\b" * n * "(_c)?\\b"), body)) == (n, true)
        end
        # (The docstring's "# Arguments" keep the library's own names: they
        # describe the C declaration. No `function` line has one.)
        @test !occursin(r"^function [^\n]*(\(ccall::|, _::|, __::|\bPtr::|\bBase::)"m, code)
        # ...and Julia lowers every function of the module: it loads.
        @test _an_lowering_errors(code) == String[]
    end

    @testset "the C++ generator" begin
        cfg = _an_config("cpp")
        tracked = Dict{String,Any}("kind" => "class", "byte_size" => "0x8", "scope" => "",
            "members" => Any[Dict{String,Any}("name" => "v", "c_type" => "long long", "julia_type" => "Clonglong",
                                              "offset" => "0x0", "size" => 8)])
        fns = Any[
            # Through a thunk (not noexcept) and through a plain call (noexcept and nounwind).
            _an_func("odd_thunk", [(n,) for n in odd]; mangled = "_Z9odd_thunkiiiiiiiiii", noexcept = false, nounwind = false),
            _an_func("odd_plain", [(n,) for n in odd]; mangled = "_Z9odd_plainiiiiiiiiii"),
            _an_func("plain_names", [(n,) for n in plain]; mangled = "_Z11plain_namesiiiiiiii", noexcept = false, nounwind = false),
            # A parameter named like the class its own signature names.
            _an_func("use", [("Tracked", "Tracked*", "Ptr{Tracked}"), ("n",)]; mangled = "_Z3useP7Trackedi",
                     noexcept = false, nounwind = false),
            # ...and one that only happens to be named like a class of the module.
            _an_func("unrelated", [("Tracked",), ("n",)]; mangled = "_Z9unrelatedii", noexcept = false, nounwind = false),
        ]
        meta = Dict{String,Any}("functions" => fns, "globals" => Dict{String,Any}(),
                                "struct_definitions" => Dict{String,Any}("Tracked" => tracked),
                                "record_abi" => Dict{String,Any}())
        res = Base.invokelatest(_AN_W.generate_introspective_module_cpp, cfg, _an_libref(), meta, "ArgNamesCpp",
                                _AN_W.create_type_registry(cfg), true)
        code = res isa Tuple ? String(first(res)) : String(res)
        @test _an_signatures(code, "odd_thunk") == [odd_want]
        @test _an_signatures(code, "odd_plain") == [odd_want]
        @test _an_signatures(code, "plain_names") == [plain]
        @test _an_signatures(code, "use") == [["Tracked_1", "n"]]
        @test _an_signatures(code, "unrelated") == [["Tracked", "n"]]     # its body never names the class
        thunk = let i = findfirst("function odd_thunk(", code); code[first(i):first(findnext("\nend", code, first(i)))] end
        @test occursin("RepliBuild.JITManager.invoke(", thunk)            # the module, not the argument
        @test occursin("Cint(RepliBuild_)", thunk) && occursin("Cint(Base_)", thunk) && occursin("Cint(arg3)", thunk)
        @test occursin("pointer_arg(Ptr{Tracked}, Tracked_1)", code)
        @test _an_lowering_errors(code) == String[]

        # A factory's constructor calls the factory and `finalizer` by name.
        plan = _AN_W._factory_ctor_plan(
            Any[_an_func("make_tracked", [("finalizer",), ("make_tracked",), ("obj",), ("handle",), ("ccall",)];
                         ret = ("Tracked*", "Ptr{Tracked}"), mangled = "_Z12make_trackediiiii")],
            (name, mangled) -> name)
        @test length(plan) == 1
        @test plan[1].call_args == ["finalizer_1", "make_tracked_2", "obj", "handle", "ccall_"]
        @test plan[1].sig_parts == plan[1].call_args .* "::Cint"
    end

    @testset "the varargs path" begin
        params = Any[_an_p("ccall", "const char*", "Cstring"), _an_p("_"), _an_p("Ptr"), _an_p("count"),
                     Dict{String,Any}("name" => "varargs...", "c_type" => "...", "julia_type" => "Any")]
        ret = Dict{String,Any}("c_type" => "int", "julia_type" => "Cint")
        (code, _) = _AN_W.generate_vararg_wrappers("logf", "logf", "logf", params, ret, [["Cint"]],
                                                   true, "logf(const char*, int, int, int, ...)", :c)
        sigs = _an_signatures(code, "logf")
        @test !isempty(sigs)
        @test all(s -> length(s) >= 4 && s[1:4] == ["ccall_", "arg2", "Ptr_", "count"], sigs)
        @test _an_lowering_errors(code) == String[]
    end
end
