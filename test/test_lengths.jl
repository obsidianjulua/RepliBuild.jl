# =============================================================================
# `[wrap.lengths]`: a returned pointer whose length is in a parameter (2026-12-31)
#
# `char *leveldb_get(…, size_t *vallen, …)` returns `vallen` bytes with no zero
# byte after them, and the wrapper read to the next one. The recipe names the
# parameter; the wrapper then makes it, calls, and copies exactly that much. This
# file holds the key and each of its errors, the two functions an entry becomes
# on every path (C, a plain C++ call, a thunk found by name or by its slot), that
# a recipe without the key wraps as before, and that the copy gives a plain call
# no GC frame. test_lengths_live.jl makes the calls.
#
# Library-free: synthetic metadata.
# =============================================================================

using Test
using RepliBuild
using Libdl
using Logging: with_logger, NullLogger
using InteractiveUtils: code_llvm
import TOML
import JSON

const _LN_W = RepliBuild.Wrapper
const _LN_CM = RepliBuild.ConfigurationManager

function _ln_config(dir, language; aot = false, wrap...)
    toml = joinpath(dir, "replibuild.toml")
    open(toml, "w") do io
        TOML.print(io, Dict("project" => Dict("name" => "measured", "root" => dir),
                            "compile" => Dict("aot_thunks" => aot),
                            "wrap" => merge(Dict{String,Any}("language" => language, "use_clang_jl" => false),
                                            Dict{String,Any}(String(k) => v for (k, v) in wrap)),
                            "cache" => Dict("enabled" => false)))
    end
    return with_logger(() -> _LN_CM.load_config(toml), NullLogger())
end

_ln_param(n, jt, ct) = Dict{String,Any}("name" => n, "julia_type" => jt, "c_type" => ct)
_ln_row(name, ret, params...; kw...) = merge(Dict{String,Any}(
    "name" => name, "mangled" => name, "demangled" => name, "class" => "", "is_method" => false, "is_vararg" => false,
    "nounwind" => true, "parameters" => Any[params...], "return_type_source" => "dwarf", "parameters_source" => "dwarf",
    "return_type" => Dict{String,Any}("julia_type" => ret[1], "c_type" => ret[2], "size" => 8)),
    Dict{String,Any}(String(k) => v for (k, v) in kw))
const _LN_N = _ln_param("n", "Ptr{Csize_t}", "size_t*")
const _LN_TEXT = _ln_param("text", "Ptr{UInt8}", "const char*")
_ln_record(members...; kind = "struct", size = 8) = Dict{String,Any}("kind" => kind, "byte_size" => "0x$(string(size; base = 16))",
    "members" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j, "offset" => "0x$o", "size" => 4) for (n, c, j, o) in members])
_ln_metadata(rows...) = Dict{String,Any}("globals" => Dict{String,Any}(), "functions" => Any[rows...],
    "struct_definitions" => Dict{String,Any}("mark" => _ln_record(("row", "int", "Cint", 0), ("at", "int", "Cint", 4)),
                                             "either" => _ln_record(("i", "int", "Cint", 0), ("f", "float", "Cfloat", 0); kind = "union", size = 4)))
_ln_c() = _ln_metadata(
    _ln_row("up_get", ("Cstring", "char*"), _LN_TEXT, _ln_param("len", "Csize_t", "size_t"), _LN_N),
    _ln_row("up_kept", ("Cstring", "const char*"), _LN_TEXT),
    _ln_row("up_head", ("Cstring", "const char*"), _LN_TEXT, _ln_param("many", "Cuint", "unsigned int")),
    _ln_row("up_raw", ("Ptr{Cvoid}", "const void*"), _ln_param("from", "Ptr{Cvoid}", "const void*"), _LN_N),
    _ln_row("up_marks", ("Ptr{mark}", "mark*"), _ln_param("", "Ptr{Int32}", "int32_t*")),
    _ln_row("up_eithers", ("Ptr{Cvoid}", "either*"), _LN_N),
    _ln_row("up_hidden", ("Ptr{Cvoid}", "struct secret*"), _LN_N),
    _ln_row("up_count", ("Cint", "int"), _LN_TEXT, _LN_N, _ln_param("s", "Cstring", "char*"), _ln_param("k", "Ptr{Csize_t}", "const size_t*")),
    _ln_row("up_logf", ("Cstring", "char*"), _LN_N, _ln_param("varargs...", "", ""); is_vararg = true),
    _ln_row("up_refused", ("Cstring", "char*"), _LN_N, _ln_param("x", "Any", "long double")))

# (the wrapper's text, what `wrap` printed), of a library that is a stand-in file.
function _ln_wrap(metadata, language; wrap...)
    mktempdir() do dir
        cfg = _ln_config(dir, language; wrap...)
        out = _LN_CM.get_output_path(cfg)
        mkpath(out)
        lib = joinpath(out, "libmeasured." * Libdl.dlext)
        write(lib, "stand-in library")
        open(io -> JSON.print(io, metadata), joinpath(out, "compilation_metadata.json"), "w")
        said = joinpath(dir, "said")
        file = open(io -> redirect_stdout(() -> with_logger(() -> _LN_W.wrap_library(cfg, lib), NullLogger()), io), said, "w")
        text = replace(read(file, String), dir => "DIR", r"^# Generated: .*$"m => "", r"(?<=@__DIR__, )\"\w{16}\"" => "KEY")
        return (text, read(said, String))
    end
end
_ln_error(f) = try f(); "" catch e; sprint(showerror, e) end
_ln_body(text, name) = (m = match(Regex("^function \\Q$name\\E\\(.*?^end\$", "ms"), text); m === nothing ? "" : String(m.match))
_ln_doc(text, name) = (m = match(Regex("^\"\"\"\\n    \\Q$name\\E\\((?:(?!\"\"\").)*\"\"\"\\nfunction \\Q$name\\E\\(", "ms"), text); m === nothing ? "" : String(m.match))

@testset "[wrap.lengths]" begin
    @testset "the key" begin
        mktempdir() do dir
            @test isempty(_ln_config(dir, "c").wrap.lengths)
            cfg = _ln_config(dir, "c"; lengths = Dict("up_get" => "n", "up_*s" => 1))
            @test cfg.wrap.lengths == Dict("up_get" => "n", "up_*s" => 1)
            _LN_CM.save_config(cfg)
            @test _LN_CM.load_config(cfg.config_file).wrap.lengths == Dict("up_get" => "n", "up_*s" => 1)
            for bad in (["up_get"], "up_get", true)
                @test occursin("[wrap.lengths] is a table", _ln_error(() -> _ln_config(dir, "c"; lengths = bad)))
            end
            for bad in ("", 0, -1, true, 1.5, ["n"])
                e = _ln_error(() -> _ln_config(dir, "c"; lengths = Dict("up_get" => bad)))
                @test occursin("[wrap.lengths] \"up_get\" = ", e) && occursin("the value is the name of one", e)
            end
            write(joinpath(dir, "rust.toml"), "[project]\nname = \"r\"\n[rust]\nmanifest = \"Cargo.toml\"\n[wrap.lengths]\nf = \"n\"\n")
            @test occursin("[wrap.lengths] is for C and C++", _ln_error(() -> _LN_CM.load_config(joinpath(dir, "rust.toml"))))
        end
        mktempdir() do dir
            write(joinpath(dir, "w.c"), "#include <stddef.h>\nchar *up_get(size_t *n) { *n = 0; return 0; }\n")
            write(joinpath(dir, "replibuild.toml"),
                  "[project]\nname = \"w\"\nroot = \"$(escape_string(dir))\"\n[wrap]\nlanguage = \"c\"\n[wrap.lengths]\nup_get = \"n\"\n")
            withenv("REPLIBUILD_JULIA_ENV" => "none") do
                redirect_stdout(() -> RepliBuild.discover(dir; force = true), devnull)
            end
            @test TOML.parsefile(joinpath(dir, "replibuild.toml"))["wrap"]["lengths"] == Dict("up_get" => "n")
        end
    end

    varargs = Dict("up_logf" => [["Cint"]])
    (before, _) = _ln_wrap(_ln_c(), "c"; varargs)
    lengths = Dict("up_get" => "n", "up_head" => "many", "up_raw" => "n", "up_marks" => 1)
    (text, said) = _ln_wrap(_ln_c(), "c"; varargs, lengths, cstring_owned = Dict("up_get" => "up_drop", "up_marks" => "free"))

    @testset "a C wrapper" begin
        get_ = _ln_body(text, "up_get")
        @test startswith(get_, "function up_get(text::Any, len::$(_LN_W._C_INTEGER_PARAM))::Union{String,Nothing}\n")
        @test occursin("n = Base.RefValue{Csize_t}(0)\n", get_)
        # The argument is held while it is read, and the memory released after.
        @test occursin("return (GC.@preserve text_c begin", get_)
        @test occursin(r"copied\(String, _rb_ptr, n\[\]\)\n\s+ccall\(\(:up_drop, LIBRARY_PATH\), Cvoid, ", get_)
        # The pair's other half: the old signature, the raw pointer.
        ptr = _ln_body(text, "up_get_ptr")
        @test startswith(ptr, "function up_get_ptr(text::Any, len::$(_LN_W._C_INTEGER_PARAM), n::Any)::Cstring\n")
        @test !occursin("copied", ptr) && !occursin("up_drop", ptr)
        # A count the caller gives stays.
        head = _ln_body(text, "up_head")
        @test startswith(head, "function up_head(text::Any, many::") && occursin("copied(String, _rb_ptr, many)", head)
        @test occursin("Union{Vector{UInt8},Nothing}", _ln_body(text, "up_raw")) && occursin("copied(UInt8,", _ln_body(text, "up_raw"))
        marks = _ln_body(text, "up_marks")
        @test startswith(marks, "function up_marks()::Union{Vector{mark},Nothing}\n") && occursin("libc_free(_rb_ptr)", marks)
        for f in ("up_get", "up_head", "up_raw", "up_marks")
            @test occursin(Regex("^export .*\\b$(f)_ptr\\b", "m"), text)
        end
        # What a user reads: the arguments the function has, and who frees.
        doc = _ln_doc(text, "up_get")
        @test occursin("up_get(text::Any, len::", doc) && !occursin("`n::", doc) && occursin("released with `up_drop`", doc)
        @test occursin("is not freed", _ln_doc(text, "up_head")) && occursin("`up_head_ptr`", _ln_doc(text, "up_head"))
        @test !any(x -> x isa Expr && x.head in (:error, :incomplete), Meta.parseall(text).args)
        # Every other function is as it was, and no key leaves no trace.
        for f in ("up_kept", "up_count", "up_logf", "up_refused", "up_hidden")
            @test _ln_body(text, f) == _ln_body(before, f) != ""
        end
        @test !occursin("ReturnedLengths", before) && !occursin("[wrap.lengths]", before)
        @test before == first(_ln_wrap(_ln_c(), "c"; varargs, lengths = Dict{String,Any}()))
    end

    @testset "with [wrap] blocking, and over the libraries of a graph" begin
        (both, _) = _ln_wrap(_ln_c(), "c"; varargs, lengths = Dict("up_get" => "n"), blocking = ["up_get"])
        @test occursin("_rb_ptr = RepliBuild.BlockingCalls.@gc_safe(ccall((:up_get,", _ln_body(both, "up_get"))
        @test occursin(strip(_LN_W._BLOCKING_DOC), _ln_doc(both, "up_get"))
        # One table for several wraps: what one library does not have, another may.
        l = _LN_W._Lengths(Dict("up_get" => "n", "other_get" => "n", "up_none" => "n"))
        for name in ("up_get", "other_get")
            _LN_W._match_lengths!(l, _ln_metadata(_ln_row(name, ("Cstring", "char*"), _LN_N)), [])
            _LN_W._bind_lengths!(l, "function $name()::Union{String,Nothing}\n    # [wrap.lengths] $name\nend\n")
        end
        e = _ln_error(() -> _LN_W._check_lengths(l))
        @test occursin("1 entry names no function", e) && occursin("\"up_none\" = \"n\": matched nothing", e) && !occursin("_get\"", e)
    end

    @testset "an entry that does not fit is an error naming it" begin
        err(entries...; kw...) = _ln_error(() -> _ln_wrap(_ln_c(), "c"; varargs, lengths = Dict(entries...), kw...))
        @test occursin("\"up_gte\" = \"n\": matched nothing", err("up_gte" => "n", "up_get" => "n"))
        @test occursin("\"up_get\" = \"n\": matched only functions that [wrap] exclude_symbols leaves out",
                       err("up_get" => "n"; exclude_symbols = ["up_get"]))
        e = err("up_get" => "size")
        @test occursin("\"up_get\" = \"size\": `up_get` has no parameter `size`; it has `text`, `len`, `n`", e)
        @test occursin("has no parameter number 4", err("up_get" => 4))
        @test occursin("`const char* text`, which is no integer", err("up_get" => "text"))
        @test occursin("`char* s`, which is no integer", err("up_count" => "s"))
        @test occursin("`const size_t* k`, which is no integer and no pointer to one it can fill", err("up_count" => "k"))
        @test occursin("`up_count` returns `int`, which is no pointer", err("up_count" => "n"))
        @test occursin("variable number of arguments", err("up_logf" => "n"))
        @test occursin("the wrapper refuses to call `up_refused`", err("up_refused" => "n"))
        # A pattern that reaches one it does not fit names that one.
        e = err("up_*t" => "n")
        @test occursin("`up_count` returns", e) && !occursin("`up_get`", e)
        @test occursin("is named by \"up_*t\" too, with another parameter", err("up_*t" => "text", "up_get" => "n")) ||
              occursin("which is no integer", err("up_*t" => "text", "up_get" => "n"))
        @test occursin("with another parameter", err("up_g*" => "n", "up_get" => 2))
        # Nothing to copy: only declared, a union.
        for f in ("up_hidden", "up_eithers")
            e = err(f => "n")
            @test occursin("\"$f\"", e) && occursin("elements of", e)
        end
    end

    @testset "C++: a plain call, a thunk, members" begin
        cls = "Store"
        this = _ln_param("this", "Ptr{Store}", "Store*")
        member(name, sym, sig, ret, params...; kw...) = _ln_row(name, ret, this, params...; mangled = sym, class = cls, is_method = true,
                                                               demangled = "Store::$name($sig)", nounwind = false, kw...)
        md() = begin
            m = _ln_metadata(
                _ln_row("quiet", ("Ptr{Cint}", "const int*"), _ln_param("from", "Cint", "int"), _LN_N; mangled = "_Z5quietiPm",
                        demangled = "quiet(int, unsigned long*)", is_noexcept = true),
                member("key", "_ZN5Store3keyEPm", "unsigned long*", ("Cstring", "const char*"), _ln_param("klen", "Ptr{Csize_t}", "size_t*")),
                member("all", "_ZN5Store3allERi", "int&", ("Ptr{mark}", "const mark*"), _ln_param("count", "Ref{Cint}", "int&")),
                member("find", "_ZN5Store4findEPKcPm", "char const*, unsigned long*", ("Cstring", "const char*"), _LN_TEXT, _LN_N),
                member("part", "_ZN5Store4partEiPm", "int, unsigned long*", ("Cstring", "const char*"), _ln_param("from", "Cint", "int"), _LN_N),
                member("part", "_ZN5Store4partEi", "int", ("Cstring", "const char*"), _ln_param("from", "Cint", "int")),
                member("data", "_ZN5Store4dataEPm", "unsigned long*", ("Cstring", "const char*"), _LN_N),
                _ln_row("data", ("Cstring", "const char*"), this; mangled = "_ZN17replibuild_default2d0EP5Store", class = cls, is_method = true,
                        demangled = "Store::data()", nounwind = false, default_arguments = Dict("of" => "_ZN5Store4dataEPm", "omitted" => 1)))
            m["struct_definitions"]["Store"] = _ln_record(("x", "int", "Cint", 0), ("y", "int", "Cint", 4))
            m
        end
        entries = Dict("quiet*" => "n", "Store::key(*" => "klen", "Store::all(*" => 1, "Store::find*" => "n", "data" => "n")
        (plain, _) = _ln_wrap(md(), "cpp")
        (text, _) = _ln_wrap(md(), "cpp"; lengths = entries)
        @test !occursin("ReturnedLengths", plain)
        quiet = _ln_body(text, "quiet")
        @test occursin("(from::Integer)::Union{Vector{Cint},Nothing}", quiet) && occursin("ccall((:_Z5quietiPm, LIBRARY_PATH), Ptr{Cint}", quiet)
        key = _ln_body(text, "Store_key")
        @test startswith(key, "function Store_key(this::Any)::Union{String,Nothing}\n")
        @test occursin("klen = Base.RefValue{Csize_t}(0)", key) && occursin("_ZN5Store3keyEPm_thunk\", Cstring, _rb_p1, _rb_p2)", key)
        @test startswith(_ln_body(text, "Store_key_ptr"), "function Store_key_ptr(this::Any, klen::Any)::Cstring\n")
        # A count by reference, named by its place (the object is not one).
        @test startswith(_ln_body(text, "Store_all"), "function Store_all(this::Any)::Union{Vector{mark},Nothing}\n")
        # What the call is made from is held until the copy is made.
        find = _ln_body(text, "Store_find")
        @test occursin(r"_rb_p2 = RepliBuild\.JITManager\.pointer_arg\(Cstring, text\)", find)
        @test occursin(r"return \(GC\.@preserve [^\n]*_rb_p2[^\n]* begin\n", find)
        # The call that leaves the count out was the same function, read to a zero byte.
        @test occursin("default2d0", plain) && !occursin("default2d0", text)
        @test occursin("copied(String, _rb_ptr, n[])", _ln_body(text, "Store_data"))
        @test [_ln_body(text, "Store_part")] == [_ln_body(plain, "Store_part")]
        # Another function that is called so is an error that says what to do.
        e = _ln_error(() -> _ln_wrap(md(), "cpp"; lengths = Dict("Store::part(int, *" => "n")))
        @test occursin("_ZN5Store4partEi, _ZN5Store4partEiPm", e) && occursin("[wrap.rename]", e)
        (renamed, _) = _ln_wrap(md(), "cpp"; lengths = Dict("Store::part(int, *" => "n"), rename = Dict("_ZN5Store4partEiPm" => "part_of"))
        @test startswith(_ln_body(renamed, "part_of"), "function part_of(this::Any, from::Integer)::Union{String,Nothing}\n")
    end

    @testset "the copy" begin
        C = RepliBuild.ReturnedLengths.copied
        bytes = UInt8[0x61, 0x00, 0x62, 0x63, 0x64]
        GC.@preserve bytes begin
            p = pointer(bytes)
            @test C(String, Cstring(p), Csize_t(3)) == "a\0b" && C(String, Cstring(p), 0) == ""
            @test C(UInt8, Ptr{Cvoid}(p), Cint(4)) == bytes[1:4]
            @test C(UInt16, Ptr{UInt16}(p + 1), 2) == [0x6200, 0x6463]      # an address no UInt16 is aligned at
            for n in (-1, typemax(UInt64))
                @test occursin("the length $n, which is no length", _ln_error(() -> C(String, Cstring(p), n)))
            end
            @test occursin("has no fields", _ln_error(() -> C(Nothing, Ptr{Nothing}(p), 1)))
        end
    end

    # A function that leaves by `longjmp` must find no GC frame (`cstring_arg`).
    @testset "a plain call holds nothing for it" begin
        m = Module(:LengthRoots)
        Core.eval(m, :(import RepliBuild))
        Core.eval(m, :(const LIBRARY_PATH = "libnowhere"))
        bare = first(_ln_wrap(_ln_c(), "c"; varargs, lengths))
        for f in ("up_get", "up_head", "up_raw")
            Core.eval(m, Meta.parse(_ln_body(bare, f)))
        end
        frame(f, T) = occursin("gcframe", sprint(io -> code_llvm(io, f, T; debuginfo = :none)))
        cases = [(:up_get, (String, Int)), (:up_get, (Ptr{UInt8}, Int)), (:up_head, (String, Int)), (:up_raw, (Ptr{Cvoid},))]
        for (f, T) in cases
            @test (f, T, frame(getfield(m, f), T)) == (f, T, false)
        end
        @test frame(m.up_get, (SubString{String}, Int))      # the detector sees one where there is one
    end
end
