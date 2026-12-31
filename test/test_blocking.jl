# =============================================================================
# `[wrap] blocking`: the functions that wait (2026-12-31)
#
# A plain `ccall` keeps Julia's collector from running until it returns, so a C
# function that waits for a thread which needs a collection never returned. The
# recipe names such functions, and each is called with `gc_safe = true`: only the
# call changes. This file holds the key, the matching with its three errors, the
# text each kind of call becomes, that no call of a named function is left as it
# was, that a recipe without the key wraps as before, and that the safe call
# holds no GC root the plain one does not. test_blocking_live.jl makes the calls.
#
# Library-free: synthetic metadata, and the metadata the precompile workload uses.
# =============================================================================

using Test
using RepliBuild
using Libdl
using Logging: with_logger, NullLogger
using InteractiveUtils: code_llvm
import TOML
import JSON

const _BL_W = RepliBuild.Wrapper
const _BL_CM = RepliBuild.ConfigurationManager

function _bl_config(dir, language; wrap...)
    toml = joinpath(dir, "replibuild.toml")
    open(toml, "w") do io
        TOML.print(io, Dict("project" => Dict("name" => "waiter", "root" => dir),
                            "wrap" => merge(Dict{String,Any}("language" => language, "use_clang_jl" => false),
                                            Dict{String,Any}(String(k) => v for (k, v) in wrap)),
                            "cache" => Dict("enabled" => false)))
    end
    return with_logger(() -> _BL_CM.load_config(toml), NullLogger())      # an unpinned [wrap.varargs] warns
end

_bl_param(n, jt, ct) = Dict{String,Any}("name" => n, "julia_type" => jt, "c_type" => ct)
_bl_c(name, ret, params...; vararg = false) = Dict{String,Any}(
    "name" => name, "mangled" => name, "demangled" => name, "class" => "", "is_method" => false, "is_vararg" => vararg,
    "nounwind" => true, "parameters" => Any[params...], "return_type_source" => "dwarf", "parameters_source" => "dwarf",
    "return_type" => Dict{String,Any}("julia_type" => ret[1], "c_type" => ret[2], "size" => 4))
_bl_c_metadata() = Dict{String,Any}("globals" => Dict{String,Any}(), "struct_definitions" => Dict{String,Any}(), "functions" => Any[
    _bl_c("up_run", ("Cint", "int"), _bl_param("loop", "Ptr{Cvoid}", "void*"), _bl_param("mode", "Cint", "int")),
    _bl_c("up_version", ("Cint", "int")),
    _bl_c("up_rest", ("Cstring", "const char*"), _bl_param("s", "Ptr{UInt8}", "const char*"), _bl_param("from", "Cint", "int")),
    _bl_c("up_logf", ("Cint", "int"), _bl_param("fmt", "Ptr{UInt8}", "const char*"), _bl_param("varargs...", "", ""); vararg = true),
    _bl_c("up_refused", ("Cint", "int"), _bl_param("x", "Any", "long double")),
])
_bl_stress() = RepliBuild._read_json(joinpath(pkgdir(RepliBuild), "src", "precompile", "stress.metadata.json"))

# (the wrapper's text, what `wrap` printed), of a library that is a stand-in file.
function _bl_wrap(metadata, language; wrap...)
    mktempdir() do dir
        cfg = _bl_config(dir, language; wrap...)
        out = _BL_CM.get_output_path(cfg)
        mkpath(out)
        lib = joinpath(out, "libwaiter." * Libdl.dlext)
        write(lib, "stand-in library")
        open(io -> JSON.print(io, metadata), joinpath(out, "compilation_metadata.json"), "w")
        said = joinpath(dir, "said")
        file = open(io -> redirect_stdout(() -> with_logger(() -> _BL_W.wrap_library(cfg, lib), NullLogger()), io), said, "w")
        # Two wraps differ in the directory, the time and the output set's key.
        text = replace(read(file, String), dir => "DIR", r"^# Generated: .*$"m => "", r"(?<=@__DIR__, )\"\w{16}\"" => "KEY")
        return (text, read(said, String))
    end
end
_bl_error(f) = try f(); "" catch e; sprint(showerror, e) end
_bl_body(text, name) = (m = match(Regex("^function \\Q$name\\E\\(.*?^end\$", "ms"), text); m === nothing ? "" : String(m.match))

# Every foreign call into the library in the parsed text: how many are made so
# that the collector can run, and the others.
function _bl_calls(text)
    safe = Ref(0)
    others = String[]
    note(ok, x) = ok ? (safe[] += 1) : push!(others, string(x))
    name(x) = x isa Expr && x.head === :. ? last(x.args).value : x
    function walk(x, inside)
        x isa Expr || return
        if x.head === :macrocall && name(x.args[1]) === Symbol("@gc_safe")
            return foreach(a -> walk(a, true), x.args)
        elseif x.head === :macrocall && x.args[1] === Symbol("@ccall")
            note(any(==(:(gc_safe = true)), x.args), x)
        elseif x.head === :call && x.args[1] === :ccall && x.args[2] isa Expr && x.args[2].head === :tuple &&
               x.args[2].args[2] in (:LIBRARY_PATH, :THUNKS_LIBRARY_PATH)
            note(inside, x)
        elseif x.head === :call && name(x.args[1]) in (:invoke, :invoke_aot_ptr) && string(x.args[1]) != "Base.invoke"
            note(startswith(string(x.args[1]), "RepliBuild.BlockingCalls."), x)
        end
        foreach(a -> walk(a, false), x.args)
    end
    walk(Meta.parseall(text), false)
    return (safe[], others)
end

@testset "[wrap] blocking" begin
    @testset "the key" begin
        mktempdir() do dir
            @test _bl_config(dir, "c").wrap.blocking == String[]
            cfg = _bl_config(dir, "c"; blocking = ["up_run", "up_*_wait"])
            @test cfg.wrap.blocking == ["up_run", "up_*_wait"]
            _BL_CM.save_config(cfg)
            @test _BL_CM.load_config(cfg.config_file).wrap.blocking == ["up_run", "up_*_wait"]
            for bad in ("up_run", ["up_run", 3], [""], Dict("up_run" => true), true)
                @test occursin("[wrap] blocking is a list", _bl_error(() -> _bl_config(dir, "c"; blocking = bad)))
            end
            write(joinpath(dir, "rust.toml"), "[project]\nname = \"r\"\n[rust]\nmanifest = \"Cargo.toml\"\n[wrap]\nblocking = [\"f\"]\n")
            @test occursin("[wrap] blocking is for C and C++", _bl_error(() -> _BL_CM.load_config(joinpath(dir, "rust.toml"))))
        end
        # `discover(force = true)` writes the file again and keeps it.
        mktempdir() do dir
            write(joinpath(dir, "w.c"), "int up_run(void) { return 0; }\n")
            write(joinpath(dir, "replibuild.toml"),
                  "[project]\nname = \"w\"\nroot = \"$(escape_string(dir))\"\n[wrap]\nlanguage = \"c\"\nblocking = [\"up_run\"]\n")
            withenv("REPLIBUILD_JULIA_ENV" => "none") do
                redirect_stdout(() -> RepliBuild.discover(dir; force = true), devnull)
            end
            @test TOML.parsefile(joinpath(dir, "replibuild.toml"))["wrap"]["blocking"] == ["up_run"]
        end
    end

    varargs = Dict("up_logf" => [["Cint"]])
    (before, _) = _bl_wrap(_bl_c_metadata(), "c"; varargs)

    @testset "a C wrapper: the call, and nothing else" begin
        (text, said) = _bl_wrap(_bl_c_metadata(), "c"; varargs, blocking = ["up_run", "up_r?st", "up_log*"])
        @test occursin("RepliBuild.BlockingCalls.@gc_safe(ccall((:up_run, LIBRARY_PATH), Cint, ", _bl_body(text, "up_run"))
        # The char* policy, and the argument held until the copy is made.
        rest = _bl_body(text, "up_rest")
        @test occursin("return (GC.@preserve s_c begin", rest)
        @test occursin("ptr = RepliBuild.BlockingCalls.@gc_safe(ccall((:up_rest, LIBRARY_PATH), Cstring, ", rest)
        @test occursin("@gc_safe(ccall(", _bl_body(text, "up_rest_ptr"))
        for f in ("up_logf", "up_logf_Cint")
            @test occursin("@ccall gc_safe = true LIBRARY_PATH.var\"up_logf\"(fmt_c::Ptr{UInt8};", _bl_body(text, f))
        end
        @test _bl_body(text, "up_version") == _bl_body(before, "up_version") != ""
        # Undone, the text is the one a recipe without the key gives.
        undone = replace(text, r"RepliBuild\.BlockingCalls\.@gc_safe\((ccall\(.*\))\)" => s"\1", "gc_safe = true " => "",
                         "\n" * _BL_W._BLOCKING_DOC => "")
        @test undone == before
        @test count(_BL_W._BLOCKING_DOC, text) == 5      # up_run, up_rest and its _ptr, up_logf and its overload
        @test occursin("wrap: 3 function(s) wait", said) && occursin("up_logf, up_rest, up_run", said)
    end

    @testset "a pattern that reaches no call is an error that says why" begin
        err(; kw...) = _bl_error(() -> _bl_wrap(_bl_c_metadata(), "c"; varargs, kw...))
        e = err(blocking = ["up_run", "up_rnu"])
        @test occursin("\"up_rnu\": matched nothing", e) && !occursin("\"up_run\"", e)
        @test occursin("\"up_ru\": matched nothing", err(blocking = ["up_ru"]))         # anchored
        @test occursin("\"up_run\": matched only functions that [wrap] exclude_symbols leaves out",
                       err(blocking = ["up_run"], exclude_symbols = ["up_run"]))
        e = err(blocking = ["up_refused"])
        @test occursin("\"up_refused\": matched only functions the wrapper makes no call to", e)
        # Two patterns on one function: neither hides the other's hit.
        @test _bl_calls(first(_bl_wrap(_bl_c_metadata(), "c"; varargs, blocking = ["up_*", "up_run"])))[1] > 0
    end

    @testset "a function that never returns stays a plain call" begin
        ir = """
        define i32 @up_run(ptr %0, i32 %1) #0 {
        }
        define void @up_fail(ptr noundef "x"(1) %0) local_unnamed_addr #1 {
        }
        define dso_local i32 @up_error() noreturn nounwind {
        }
        declare void @up_away() #1
        attributes #0 = { nounwind "no-return"="noreturn" }
        attributes #1 = { mustprogress noreturn nounwind }
        """
        # `#1` of another file is another group.
        other = "define void @up_other() #1 {\n}\nattributes #1 = { nounwind }\n"
        md = mktempdir() do dir
            files = joinpath.(dir, ["a.ll", "b.ll"])
            write.(files, (ir, other))
            @test RepliBuild.Compiler._noreturn_definitions(files) == Set(["up_fail", "up_error"])
            md = _bl_c_metadata()
            push!(md["functions"], _bl_c("up_fail", ("Cvoid", "void"), _bl_param("s", "Ptr{UInt8}", "const char*")),
                  _bl_c("up_error", ("Cint", "int")),
                  merge(_bl_c("up_also", ("Cint", "int")), Dict{String,Any}("alias_of" => "up_error")))
            RepliBuild.Compiler._mark_noreturn!(md["functions"], files)
        end
        never = [f["name"] for f in md if f["noreturn"]]
        @test never == ["up_fail", "up_error", "up_also"] && length(md) == 8
        whole = merge(_bl_c_metadata(), Dict{String,Any}("functions" => md))
        (plain, _) = _bl_wrap(whole, "c"; varargs)
        (text, said) = _bl_wrap(whole, "c"; varargs, blocking = ["*"])
        for f in never
            @test _bl_body(text, f) == _bl_body(plain, f) != ""
        end
        @test occursin("@gc_safe(", _bl_body(text, "up_run"))
        @test occursin("3 function(s) named in [wrap] blocking never return to their caller, and are called as before: up_also, up_error, up_fail", said)
        @test !occursin("Run RepliBuild.build again", said)
        @test occursin("\"up_[fe]*\": matched nothing", _bl_error(() -> _bl_wrap(whole, "c"; varargs, blocking = ["up_[fe]*"])))
        e = _bl_error(() -> _bl_wrap(whole, "c"; varargs, blocking = ["up_run", "up_fail"]))
        @test occursin("\"up_fail\": matched only functions that never return to their caller, which cannot be called so: up_fail", e)
        # Metadata from before the build recorded it.
        (_, old) = _bl_wrap(_bl_c_metadata(), "c"; varargs, blocking = ["up_run"])
        @test occursin("cannot tell which functions never return", old) && occursin("Run RepliBuild.build again", old)
        # No IR to read (ingest): no answer, not "returns".
        @test !any(f -> haskey(f, "noreturn"), RepliBuild.Compiler._mark_noreturn!(_bl_c_metadata()["functions"], nothing))
    end

    @testset "C++: a plain call, a thunk, and every way an object is ended" begin
        md = _bl_stress()
        (plain, _) = _bl_wrap(md, "cpp")
        @test !occursin("BlockingCalls", plain) && !occursin("gc_safe", plain) && !occursin("waits!", plain)
        (text, said) = _bl_wrap(md, "cpp"; blocking = ["compute_fft", "get_area", "geom::Ticket::~Ticket()", "~Circle",
                                                       "geom::Segment2D::Segment2D(geom::Point2D, geom::Point2D)"])
        @test occursin("@gc_safe(ccall((:compute_fft, LIBRARY_PATH)", _bl_body(text, "compute_fft"))
        @test occursin("RepliBuild.BlockingCalls.invoke(\"_mlir_ciface_get_area_thunk\"", _bl_body(text, "get_area"))
        # By value, held where C++ built it.
        @test occursin(r"^const (_RB_OWN_\d+) = .*replibuild_own_end_0.*\nRepliBuild\.CxxObjects\.waits!\(\1\)$"m, text)
        # A pattern is one name, not every destructor.
        @test _bl_body(text, "get_perimeter") == _bl_body(plain, "get_perimeter") != ""
        ends(t, sym) = [occursin("@gc_safe", l) for l in split(t, '\n') if occursin("ccall((:$sym, LIBRARY_PATH), Cvoid", l)]
        circle = something(match(r"mutable struct (?:Managed)?Circle\n.*?^end$"ms, text)).match
        sym = something(match(r"ccall\(\(:(\w+), LIBRARY_PATH\), Cvoid", circle))[1]
        @test all(ends(text, sym)) && !isempty(ends(text, sym)) && !any(ends(plain, sym))
        @test occursin("Circle::~Circle", said)
        @test !isempty(_bl_calls(text)[2])               # the others are as they were
        # A return type is never what a pattern matches.
        @test occursin("matched nothing", _bl_error(() -> _bl_wrap(md, "cpp"; blocking = ["int *"])))
    end

    # Whatever emitter wrote it: with every function named, no call into the
    # library is left that the collector waits for.
    @testset "\"*\" leaves no plain call" begin
        for (md, language, least) in ((_bl_c_metadata(), "c", 6), (_bl_stress(), "cpp", 100))
            kw = language == "c" ? (; varargs) : (;)
            (safe, others) = _bl_calls(first(_bl_wrap(md, language; blocking = ["*"], kw...)))
            @test (language, others) == (language, String[])
            @test safe >= least
            (none, all_) = _bl_calls(first(_bl_wrap(md, language; kw...)))       # the walk sees them
            @test none == 0 && length(all_) >= least
        end
    end

    @testset "the forms the synthetic libraries do not have" begin
        b = _BL_W._BlockingCalls(["f"])
        push!(b.symbols["f"], "_Z1fi")
        text = """
        const _THUNK_SLOTS = Tuple{Base.RefValue{Ptr{Cvoid}},String}[
            (_FPTR__Z1fi, "_mlir_ciface__Z1fi_thunk_inplace"),
            (_FPTR__Z1gi, "_mlir_ciface__Z1gi_thunk"),
        ]
        \"""
            f(x)
        \"""
        function f(x)
            return RepliBuild.JITManager.invoke_aot_ptr(_FPTR__Z1fi[], Cint, x)
        end
        g(x) = RepliBuild.JITManager.invoke_aot_ptr(_FPTR__Z1gi[], Cint, x)
        v(x) = ccall((:thunk__Z1fi, THUNKS_LIBRARY_PATH), Cint, (Cint,), h(x, ")"))
        """
        out = _BL_W._with_blocking_calls(text, b)
        @test occursin("return RepliBuild.BlockingCalls.invoke_aot_ptr(_FPTR__Z1fi[], Cint, x)", out)
        @test occursin("g(x) = RepliBuild.JITManager.invoke_aot_ptr(", out)
        @test occursin("@gc_safe(ccall((:thunk__Z1fi, THUNKS_LIBRARY_PATH), Cint, (Cint,), h(x, \")\")))\n", out)
        @test occursin("    f(x)\n\n$(_BL_W._BLOCKING_DOC)\"\"\"\nfunction f(x)", out)
        # A function the recipe names is no `llvmcall`.
        @test !_BL_W._is_blocking("_Z1fi")
        @test _BL_W.with_blocking_calls(() -> (_BL_W._is_blocking("_Z1fi"), _BL_W._is_blocking("_Z1gi")), b,
                                        Dict{String,String}())[1] == (true, false)
    end

    @testset "the write-time checks read the new forms" begin
        gc(call) = "RepliBuild.BlockingCalls.@gc_safe($call)"
        mod(body; sig = "f(x)") = "module M\nfunction $sig\n    return $body\nend\nend\n"
        for call in (gc("ccall((:f, LIBRARY_PATH), RET, (ARG,), x)"), "@ccall gc_safe = true LIBRARY_PATH.var\"f\"(x::ARG;)::RET")
            t(ret, arg) = mod(replace(call, "RET" => ret, "ARG" => arg))
            @test _BL_W._assert_no_any_ccall_return(t("Cint", "Cint"), "M") === nothing
            @test_throws ErrorException _BL_W._assert_no_any_ccall_return(t("Any", "Cint"), "M")
            @test _BL_W._assert_no_any_ccall_argument(t("Cint", "Cint"), "M") === nothing
            @test_throws ErrorException _BL_W._assert_no_any_ccall_argument(t("Cint", "Any"), "M")
            @test isempty(_BL_W._undefined_ccall_types(t("Cint", "Cint")))
            @test first.(_BL_W._undefined_ccall_types(t("Cint", "Ptr{Nowhere}"))) == ["Nowhere"]
            @test_throws ErrorException _BL_W._assert_cstring_policy(t("Cstring", "Cint"), "M")
        end
        @test_throws ErrorException _BL_W._assert_cstring_policy(
            mod("RepliBuild.BlockingCalls.invoke(\"_mlir_ciface_f_thunk\", Cstring, x)"), "M")
        @test_throws ErrorException _BL_W._assert_no_shadowed_ccall_types(
            mod(gc("ccall((:f, LIBRARY_PATH), Cint, (Ptr{q},), q)"); sig = "f(q)"), "M")
        @test _BL_W._thunks_named_in_text(gc("ccall((:thunk__Z1f, THUNKS_LIBRARY_PATH), Cint, (), )") *
            "RepliBuild.BlockingCalls.invoke(\"_mlir_ciface__Z1g_thunk\")" *
            "RepliBuild.BlockingCalls.invoke_aot_ptr(_FPTR_h[])", Dict("_FPTR_h" => "_Z1h_thunk")) == Set(["_Z1f", "_Z1g", "_Z1h"])
    end

    @testset "the safe call is the plain call with one flag, and holds nothing more" begin
        calls(ex) = (found = Any[]; walk(x) = x isa Expr && (x.head === :call && x.args[1] === :ccall && push!(found, x); foreach(walk, x.args)); walk(ex); found)
        ex = macroexpand(@__MODULE__, :(RepliBuild.BlockingCalls.@gc_safe(ccall((:f, LIB), Cint, (Ptr{UInt8}, Cint), a, b + 1))))
        c = only(calls(ex))
        @test c.args[2] == Expr(:tuple, QuoteNode(:f), :LIB) && c.args[3].head === :cconv && c.args[3].args[1][end] === true
        @test c.args[4:end] == Any[:Cint, :((Ptr{UInt8}, Cint)), :a, :(b + 1)]
        @test_throws Exception macroexpand(@__MODULE__, :(RepliBuild.BlockingCalls.@gc_safe(f(x))))

        # The wrappers of test_cstring_arg_roots.jl's shapes, in both forms, never opened.
        loaded(text) = (m = Module(:BlockingRoots); Core.eval(m, :(import RepliBuild));
                        Core.eval(m, :(const LIBRARY_PATH = "libnowhere"));
                        for f in ("up_run", "up_rest", "up_logf_Cint"); Core.eval(m, Meta.parse(_bl_body(text, f))); end; m)
        plain = loaded(before)
        safe = loaded(first(_bl_wrap(_bl_c_metadata(), "c"; varargs, blocking = ["*"])))
        frame(f, T) = occursin("gcframe", sprint(io -> code_llvm(io, f, T; debuginfo = :none)))
        S, P = String, Ptr{UInt8}
        cases = [(:up_run, (Ptr{Cvoid}, Int)), (:up_run, (Ptr{Cvoid}, Int32)), (:up_rest, (S, Int)), (:up_rest, (P, Int)),
                 (:up_rest, (Cstring, Int)), (:up_logf_Cint, (S, Int)), (:up_logf_Cint, (P, Int32))]
        for (f, T) in cases
            @test (f, T, frame(getfield(plain, f), T), frame(getfield(safe, f), T)) == (f, T, false, false)
        end
        @test frame(safe.up_rest, (SubString{String}, Int))      # the detector sees one where there is one
    end
end
