# =============================================================================
# What a wrapper's docstrings say of a callback (2026-12-30)
#
# A callback is a function's parameter or a record's member, and both say the
# same thing through one derivation (`_callback_signature`): a `@cfunction` line
# that can be pasted, or the C signature and why there is no such line. The line
# ended in a stray ` Ptr{Cvoid}` and was no Julia, and a member said nothing.
#
# Library-free: synthetic metadata, no toolchain. test_callback_docs_live.jl
# pastes the lines and calls through them.
# =============================================================================

using Test
using RepliBuild
using Libdl

isdefined(@__MODULE__, :TestSupport) ||
    include(joinpath(@__DIR__, "support", "TestSupport.jl"))
using .TestSupport

const _CBD_W = RepliBuild.Wrapper
const _CBD_LIB = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))

_cbd_m(name, c, j, off, size; kw...) = Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => j,
    "offset" => "0x" * string(off; base = 16), "size" => size, (String(k) => v for (k, v) in kw)...)
_cbd_cb(name, sig, off) = _cbd_m(name, sig, "Ptr{Cvoid}", off, 8)
_cbd_rec(size, members...; kind = "struct") =
    Dict{String,Any}("kind" => kind, "byte_size" => "0x" * string(size; base = 16), "members" => Any[members...])

# The types every signature below names. `tight` is packed: C passes it in
# memory, and a Julia function pointer would read registers.
_cbd_types() = Dict{String,Any}(
    "pos" => _cbd_rec(8, _cbd_m("row", "int", "Cint", 0, 4), _cbd_m("col", "int", "Cint", 4, 4)),
    "tight" => _cbd_rec(9, _cbd_m("tag", "char", "UInt8", 0, 1), _cbd_m("a", "int", "Cint", 1, 4),
                        _cbd_m("b", "int", "Cint", 5, 4)),
    "key" => _cbd_rec(8, _cbd_m("i", "int", "Cint", 0, 4), _cbd_m("p", "void*", "Ptr{Cvoid}", 0, 8); kind = "union"))

function _cbd_fn(sig; typedef = nothing)
    p = Dict{String,Any}("name" => "cb", "julia_type" => "Ptr{Cvoid}", "c_type" => sig, "function_pointer_signature" => sig)
    typedef === nothing || (p["function_pointer_typedef"] = typedef)
    row = only(RepliBuild.Compiler.parse_function_signatures([Dict{String,Any}("mangled" => "take", "demangled" => "take")]))
    row["parameters"] = Any[p]
    row["return_type"] = Dict{String,Any}("c_type" => "void", "julia_type" => "Cvoid", "size" => 0)
    row["is_noexcept"] = true
    return row
end

function _cbd_generate(lang; functions = Any[], types = Dict{String,Any}(), typedefs = nothing, listed = true, docs = true)
    dir = mktempdir()
    toml = joinpath(dir, "replibuild.toml")
    write(toml, "[project]\nname = \"cbdocs\"\nroot = \"$(escape_string(dir))\"\n[wrap]\nlanguage = \"$lang\"\n" *
                "[types]\nstrictness = \"warn\"\nallow_unknown_structs = true\n")
    cfg = RepliBuild.ConfigurationManager.load_config(toml)
    md = Dict{String,Any}("functions" => functions, "struct_definitions" => merge(_cbd_types(), types))
    listed && (md["function_pointer_parameters"] = true)
    typedefs === nothing || (md["function_pointer_typedefs"] = typedefs)
    gen = lang == "cpp" ? _CBD_W.generate_introspective_module_cpp : _CBD_W.generate_introspective_module_c
    out = redirect_stdout(() -> gen(cfg, _CBD_LIB, md, "CbDocs", _CBD_W.create_type_registry(cfg), docs), devnull)
    text = out isa Tuple ? String(first(out)) : String(out)
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(text).args)
    return text
end

# The docstring a wrapper gives a type, read as Julia reads it.
function _cbd_type_doc(text, name)
    found = nothing
    for top in Meta.parseall(text).args, x in (Meta.isexpr(top, :module) ? top.args[3].args : ())
        Meta.isexpr(x, :macrocall) && x.args[1] == GlobalRef(Core, Symbol("@doc")) && x.args[4] === Symbol(name) &&
            (found = x.args[3])
    end
    return found
end

@testset "What a docstring says of a callback" begin
    # C signature => the example's arguments, or a piece of the reason there is none.
    cases = [
        "function_ptr(int; int, void*)*" => "my_callback, Cint, (Cint, Ptr{Cvoid},)",
        "function_ptr(void)*" => "my_callback, Cvoid, ()",
        "function_ptr(void; pos*, unsigned char)*" => "my_callback, Cvoid, (Ptr{pos}, UInt8,)",
        "function_ptr(int; function_ptr(int; int)*, int)*" => "my_callback, Cint, (Ptr{Cvoid}, Cint,)",
        # A pointer to a type the module does not have, a system struct's.
        "function_ptr(void; const sockaddr*, int)*" => "my_callback, Cvoid, (Ptr{Cvoid}, Cint,)",
        "function_ptr(pos; pos, unsigned int)*" => "my_callback, pos, (pos, Cuint,)",
        "function_ptr(int; const char*, ...)*" => r"it is variadic",
        "function_ptr(int; tight)*" => r"it takes `tight` by value",
        "function_ptr(tight; int)*" => r"it returns `tight` by value",
        "function_ptr(void; long double)*" => r"no type for `long double` by value",
        "function_ptr(void; nowhere)*" => r"`nowhere`",
        "function_ptr(void; int)**" => r"it is not a plain pointer to a function",
    ]

    @testset "$lang: a parameter and a member say the same" for lang in ("c", "cpp")
        checked = 0
        for (sig, want) in cases
            code = _cbd_generate(lang; functions = Any[_cbd_fn(sig)])
            member = _cbd_generate(lang; types = Dict{String,Any}(
                "holder" => _cbd_rec(16, _cbd_m("user", "void*", "Ptr{Cvoid}", 0, 8), _cbd_cb("cb", sig, 8))))
            for (what, text) in (("parameter", code), ("member", member))
                what == "member" && endswith(sig, "**") && continue       # the address of one: data, not a callback
                lines = cfunction_examples(text)
                if want isa String
                    @test (lang, what, sig, lines) == (lang, what, sig, [("callback = @cfunction($want)", true)])
                    @test occursin("- `cb::Ptr{Cvoid}` - Callback function\n", text)
                else
                    @test (lang, what, sig, lines) == (lang, what, sig, Tuple{String,Bool}[])
                    @test (sig, occursin("- `cb::Ptr{Cvoid}` - Callback function (signature: $sig)", text)) == (sig, true)
                    reason = match(r"^ *`cb` has no `@cfunction` example: (.*)$"m, text)
                    @test (lang, what, sig, reason !== nothing && occursin(want, reason[1])) == (lang, what, sig, true)
                end
                checked += 1
            end
        end
        @test checked == 2length(cases) - 1
    end

    @testset "$lang: a record's docstring" for lang in ("c", "cpp")
        cmp = "function_ptr(int; const pos*, const pos*)*"
        text = _cbd_generate(lang; types = Dict{String,Any}(
            "input" => _cbd_rec(40, _cbd_m("on", "int", "Cint", 0, 4), _cbd_cb("read", "function_ptr(int; void*)*", 8),
                                _cbd_m("table", "function_ptr(void; int)*[2]", "NTuple{2, Ptr{Cvoid}}", 16, 16),
                                _cbd_m("type", "int", "Cint", 32, 4)),
            "held" => _cbd_rec(16, _cbd_m("k", "key", "key", 0, 8), _cbd_cb("cmp", cmp, 8)),
            "slot" => _cbd_rec(8, _cbd_cb("call", cmp, 0), _cbd_m("raw", "long", "Clong", 0, 8); kind = "union")))
        doc = _cbd_type_doc(text, "input")
        @test doc isa AbstractString
        @test startswith(something(doc, ""), "    input\n\n")
        fields = [m[1] for m in eachmatch(r"^(- .*)$"m, something(doc, ""))]
        @test "- `read::Ptr{Cvoid}` - Callback function" in fields
        @test "- `table::NTuple{2, Ptr{Cvoid}}` - Callback function" in fields
        @test "- `type_::Cint`" in fields                       # the field's name, not C's
        # The field's type is what it was: consumers build these records.
        @test occursin(r"^    read::Ptr\{Cvoid\}$"m, text)
        @test last.(cfunction_examples(something(doc, ""), text)) == [true, true]
        # Held as bytes: the callbacks, by the names their accessors answer to.
        for (name, m) in (("held", "cmp"), ("slot", "call"))
            d = something(_cbd_type_doc(text, name), "")
            @test (name, occursin("- `$m` - Callback function\n", d)) == (name, true)
            @test (name, cfunction_examples(d, text)) == (name, [("callback = @cfunction(my_callback, Cint, (Ptr{pos}, Ptr{pos},))", true)])
        end
        @test _cbd_type_doc(text, "pos") === nothing             # no callback, no docstring
        @test _cbd_type_doc(_cbd_generate(lang; docs = false,
            types = Dict{String,Any}("input" => _cbd_rec(8, _cbd_cb("read", cmp, 0)))), "input") === nothing
    end

    @testset "cpp: a vtable pointer is no callback, a reference is an address" begin
        text = _cbd_generate("cpp"; types = Dict{String,Any}(
            "Shape" => _cbd_rec(16, _cbd_m("_vptr\$Shape", "function_ptr(int)**", "Ptr{Cvoid}", 0, 8),
                                _cbd_m("n", "int", "Cint", 8, 4)),
            "refs" => _cbd_rec(8, _cbd_cb("f", "function_ptr(int; const pos&, int&)*", 0))))
        @test _cbd_type_doc(text, "Shape") === nothing
        @test cfunction_examples(text) == [("callback = @cfunction(my_callback, Cint, (Ptr{pos}, Ptr{Cint},))", true)]
    end

    @testset "$lang: the compiler's signature, not the header's text" for lang in ("c", "cpp")
        # What the header reader makes of `void (*tick)(void)` and of an unnamed
        # `unsigned char`: a `Cvoid` argument, which `@cfunction` refuses, and `Cuint`.
        typedefs = Dict{String,Any}(
            "tick_fn" => Dict{String,Any}("return_type" => "void", "parameters" => Any["void"]),
            "byte_fn" => Dict{String,Any}("return_type" => "int", "parameters" => Any["unsigned char"]),
            "addr_cb" => Dict{String,Any}("return_type" => "void", "parameters" => Any["const struct sockaddr*", "int"]))
        example(sig, td; kw...) = first.(cfunction_examples(_cbd_generate(lang; functions = Any[_cbd_fn(sig; typedef = td)], typedefs, kw...)))
        @test example("function_ptr(void)*", "tick_fn") == ["callback = @cfunction(my_callback, Cvoid, ())"]
        @test example("function_ptr(int; unsigned char)*", "byte_fn") == ["callback = @cfunction(my_callback, Cint, (UInt8,))"]
        # libuv's `uv_getaddrinfo_cb`: the header reader named `_UnsafeUnknown`,
        # which no module has.
        @test example("function_ptr(void; const sockaddr*, int)*", "addr_cb") ==
              ["callback = @cfunction(my_callback, Cvoid, (Ptr{Cvoid}, Cint,))"]
        # Metadata from before signatures listed parameters has the header alone.
        @test example("function_ptr(void)*", "addr_cb"; listed = false) == ["callback = @cfunction(my_callback, Cvoid, (Ptr{Cvoid}, Cint,))"]
        @test example("function_ptr(void)*", "tick_fn"; listed = false) == ["callback = @cfunction(my_callback, Cvoid, ())"]
        old = _cbd_generate(lang; functions = Any[_cbd_fn("function_ptr(int)*")], listed = false)
        @test isempty(cfunction_examples(old))
        @test occursin("rebuild it to get one", old)
    end

    @testset "$lang: the section's heading is a heading" for lang in ("c", "cpp")
        # Indented by four columns or more, Markdown shows it as code.
        text = _cbd_generate(lang; functions = Any[_cbd_fn("function_ptr(void)*")])
        @test occursin(r"^# Callback Signatures$"m, text)
    end
end
