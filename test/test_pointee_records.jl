# =============================================================================
# A system struct a function fills through a pointer (2026-12-31)
#
#     int uv_ip4_addr(const char *ip, int port, struct sockaddr_in *addr);
#
# `struct sockaddr_in` is a system header's, so its layout is kept out of
# `struct_definitions`, and nothing crosses it by value. The wrapper had
# `struct sockaddr_in end`, and `Ref(sockaddr_in())`, the manual's way to pass an
# out-parameter, was the address of an object of no size: C wrote 16 bytes over
# other Julia objects with no error, and the process died in a later collection
# (the Hub's libuv; re2's `std::optional<int> *` is the same type in C++).
#
# Two halves. A type the module cannot lay out is a `RepliBuild.NoLayout.Record`,
# of which Julia makes none, in any spelling. And a system struct an exported
# function takes by pointer is laid out like the library's own.
#
# No compiler: the build's decision on made-up DWARF tables, the runtime type,
# and both generators' text loaded against libjulia. test_pointee_records_live.jl
# builds a library and calls it.
# =============================================================================

using Test
using RepliBuild
using Libdl

const _PR_C = RepliBuild.Compiler
const _PR_W = RepliBuild.Wrapper
const _PR_N = RepliBuild.NoLayout
const _PR_LIB = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))

_pr_member(n, jt, ct, off, size; kw...) = merge(Dict{String,Any}("name" => n, "julia_type" => jt, "c_type" => ct,
    "offset" => "0x" * string(off; base = 16), "size" => size), Dict{String,Any}(String(k) => v for (k, v) in kw))
_pr_rec(size, members...; kind = "struct") = Dict{String,Any}("kind" => kind, "byte_size" => "0x" * string(size; base = 16),
                                                             "members" => Any[members...])
_pr_facts(size; pass = nothing, empty = false, scope = "") =
    Dict{String,Any}("byte_size" => "0x" * string(size; base = 16), "pass" => pass, "empty" => empty, "scope" => scope)

const _PR_TOOLCHAIN = Dict{String,Any}(
    "in_addr" => _pr_rec(4, _pr_member("s_addr", "UInt32", "uint32_t", 0, 4)),
    "sockaddr_in" => _pr_rec(16, _pr_member("sin_family", "Cushort", "unsigned short", 0, 2),
                             _pr_member("sin_port", "UInt16", "uint16_t", 2, 2),
                             _pr_member("sin_addr", "in_addr", "in_addr", 4, 4),
                             _pr_member("sin_zero", "NTuple{8, UInt8}", "unsigned char[8]", 8, 8)),
    "mutex_t" => _pr_rec(40, _pr_member("__size", "NTuple{40, UInt8}", "char[40]", 0, 40),
                         _pr_member("__align", "Clong", "long", 0, 8); kind = "union"),
    "timespec" => _pr_rec(16, _pr_member("tv_sec", "Clong", "long", 0, 8), _pr_member("tv_nsec", "Clong", "long", 8, 8)),
    "itimer" => _pr_rec(8, _pr_member("n", "Clong", "long", 0, 8)),
    "stat" => _pr_rec(32, _pr_member("st_size", "Clong", "long", 0, 8), _pr_member("st_atim", "timespec", "timespec", 8, 16),
                      _pr_member("st_ino", "Culong", "unsigned long", 24, 8)),
    "bits" => _pr_rec(4, _pr_member("a", "Cuint", "unsigned int", 0, 4; bit_size = 3, data_bit_offset = 0)),
    "holey" => _pr_rec(16, _pr_member("m", "Any", "mystery", 0, 16)),
    "guard" => _pr_rec(8, _pr_member("p", "Ptr{Cvoid}", "void*", 0, 8)),
    "optional<int>" => _pr_rec(8, _pr_member("v", "Cint", "int", 0, 4), _pr_member("e", "Bool", "bool", 4, 1)),
    "ratio" => _pr_rec(8, _pr_member("n", "Clong", "long", 0, 8)))
const _PR_FACTS = merge(Dict{String,Any}(k => _pr_facts(parse(Int, d["byte_size"])) for (k, d) in _PR_TOOLCHAIN),
    Dict{String,Any}("guard" => _pr_facts(8; pass = "reference"), "optional<int>" => _pr_facts(8; pass = "value", scope = "std"),
                     "ratio" => _pr_facts(8; scope = "std::chrono"), "nothrow_t" => _pr_facts(1; pass = "value", empty = true, scope = "std"),
                     "twice" => merge(_pr_facts(8), Dict{String,Any}("conflict" => true))))

_pr_records(parameters, named = parameters; structs = Dict{String,Any}()) =
    _PR_C._pointee_records(structs, _PR_TOOLCHAIN, _PR_FACTS, parameters, named)
_pr_laid(r) = sort!(String[k for (k, v) in r if haskey(v, "definition")])

@testset "which system records the build describes" begin
    # One pointer, qualified or not: the record, and what it holds by value.
    for t in ("sockaddr_in*", "const sockaddr_in*", "sockaddr_in* const")
        r = _pr_records([t])
        @test _pr_laid(r) == ["in_addr", "sockaddr_in"]
        @test r["sockaddr_in"]["byte_size"] == 16 && r["sockaddr_in"]["empty"] == false
        @test length(r["sockaddr_in"]["definition"]["members"]) == 4
    end
    @test _pr_laid(_pr_records(["stat*", "mutex_t*"])) == ["mutex_t", "stat", "timespec"]
    # Named, but not as such a parameter: the size alone.
    for (parameters, named) in ((String[], ["itimer*"]), (["itimer**"], ["itimer**"]), (["itimer&"], ["itimer&"]),
                                (["itimer*&"], ["itimer*&"]), (["itimer*[4]"], ["itimer*[4]"]))
        r = _pr_records(parameters, named)
        @test _pr_laid(r) == String[]
        @test r["itimer"]["byte_size"] == 8
    end
    # A class C++ passes by its address, the standard library's own, a template,
    # and a record with a part nothing lays out: the size alone.
    for (t, n) in ("guard*" => 8, "optional<int>*" => 8, "ratio*" => 8, "holey*" => 16)
        r = _pr_records([t])
        @test _pr_laid(r) == String[]
        @test r[chop(t)]["byte_size"] == n
    end
    @test _pr_records(["const nothrow_t*"])["nothrow_t"]["empty"] == true
    @test _pr_records(["twice*"])["twice"] == Dict{String,Any}("conflict" => true)
    # Nothing to say: a declaration, a scalar, a function pointer, `void*`, and
    # what the library's own table already has.
    @test isempty(_pr_records(["ctx*", "int*", "function_ptr(int; sockaddr_in*)*", "void*", "unknown"]))
    @test isempty(_pr_records(["timespec*"]; structs = Dict{String,Any}("timespec" => _PR_TOOLCHAIN["timespec"])))
    # What a described record points at is named by it.
    tc = merge(_PR_TOOLCHAIN, Dict{String,Any}("msg" => _pr_rec(8, _pr_member("t", "Ptr{itimer}", "itimer*", 0, 8))))
    r = _PR_C._pointee_records(Dict{String,Any}(), tc, merge(_PR_FACTS, Dict{String,Any}("msg" => _pr_facts(8))), ["msg*"], ["msg*"])
    @test _pr_laid(r) == ["msg"] && r["itimer"]["byte_size"] == 8
end

# ── The runtime type ─────────────────────────────────────────────────────────

struct _PRSized <: _PR_N.Record; _PRSized(::_PR_N.Never) = new(); end
_PR_N.byte_size(::Type{_PRSized}) = 16
struct _PRDeclared <: _PR_N.Record; _PRDeclared(::_PR_N.Never) = new(); end
struct _PRNamed <: _PR_N.Record; _PRNamed(::_PR_N.Never) = new(); end
_PRNamed() = 5                    # a library function with the type's name

_pr_ptr(::Type{T}, x) where {T} = (c = Base.cconvert(Ptr{T}, x); GC.@preserve c UInt(Base.unsafe_convert(Ptr{T}, c)))
_pr_ref(::Type{T}, x) where {T} = (c = Base.cconvert(Ref{T}, x); GC.@preserve c UInt(Base.unsafe_convert(Ref{T}, c)))
_pr_void(x) = (c = Base.cconvert(Ptr{Cvoid}, x); GC.@preserve c UInt(Base.unsafe_convert(Ptr{Cvoid}, c)))

# Every way to have storage of a `T`, up to the call that would take its address.
function _pr_spellings(::Type{T}) where {T}
    one = GC.@preserve T unsafe_load(Ptr{T}(pointer(zeros(UInt8, 16))))
    return Pair{String,Function}[
        "T()" => () -> T(), "T(bytes)" => () -> T(ntuple(_ -> 0x00, 16)),
        "Ref(T())" => () -> Ref(T()), "Ref{T}()" => () -> Ref{T}(), "Ref(x)" => () -> Ref(one), "Ref{T}(x)" => () -> Ref{T}(one),
        "zeros" => () -> zeros(T, 1), "zero" => () -> zero(T),
        "Vector" => () -> _pr_ptr(T, Vector{T}(undef, 1)), "Vector at void*" => () -> _pr_void(Vector{T}(undef, 1)),
        "Vector at Ref" => () -> _pr_ref(T, Vector{T}(undef, 1)), "Matrix" => () -> _pr_ptr(T, Matrix{T}(undef, 1, 1)),
        "view" => () -> _pr_ptr(T, view(Vector{T}(undef, 2), 1:1)), "Memory" => () -> _pr_ptr(T, Memory{T}(undef, 1)),
        "Ref(array, i)" => () -> _pr_ptr(T, Ref(Vector{T}(undef, 1), 1)), "RefValue" => () -> _pr_ptr(T, Base.RefValue{T}()),
        "a value at Ref{T}" => () -> _pr_ref(T, one), "pointer(vector)" => () -> pointer(Vector{T}(undef, 1))]
end

@testset "Julia makes no value of a type with no layout" begin
    for T in (_PRSized, _PRDeclared)
        cases = _pr_spellings(T)
        errors = [name => (try; f(); nothing; catch e; e; end) for (name, f) in cases]
        @test length(errors) == 18
        @test [n for (n, e) in errors if !(e isa ArgumentError)] == String[]
    end
    say(T) = sprint(showerror, try; T(); catch e; e; end)
    @test occursin("`_PRSized` is 16 bytes in C", say(_PRSized)) && occursin("zeros(UInt8, 16)", say(_PRSized))
    @test occursin("its size is not known", say(_PRDeclared)) && occursin("a pointer the library returned", say(_PRDeclared))
    @test _PRNamed() == 5
    # What a caller really has passes as it did.
    buf = zeros(UInt8, 16)
    GC.@preserve buf begin
        p = UInt(pointer(buf))
        @test _pr_ptr(_PRSized, buf) == p && _pr_ptr(_PRSized, Ptr{_PRSized}(p)) == p && _pr_ptr(_PRSized, Ptr{Cvoid}(p)) == p
        @test _pr_ref(_PRSized, Ptr{_PRSized}(p)) == p
    end
    @test _pr_ptr(_PRSized, C_NULL) == 0
    @test Ref(Ptr{_PRSized}(C_NULL))[] == C_NULL && length(fill(Ptr{_PRSized}(C_NULL), 3)) == 3
    @test isempty(detect_ambiguities(_PR_N, Base))
end

# ── The generators ───────────────────────────────────────────────────────────

_pr_fn(n, params, jt = "Cint", ct = "int") = Dict{String,Any}("name" => n, "mangled" => n, "demangled" => n,
    "is_noexcept" => true, "nounwind" => true,
    "parameters" => Any[Dict{String,Any}("name" => a, "julia_type" => j, "c_type" => c) for (a, j, c) in params],
    "return_type" => Dict{String,Any}("julia_type" => jt, "c_type" => ct))

function _pr_metadata(; laid::Bool = true, extra = Any[])
    pointers = ["sockaddr_in*", "mutex_t*", "stat*", "bits*", "guard*", "itimer*"]
    recs = _pr_records(laid ? filter(!=("itimer*"), pointers) : String[], vcat(pointers, ["const nothrow_t*"]))
    return Dict{String,Any}("globals" => Dict{String,Any}(), "record_abi" => Dict{String,Any}(),
        "pointee_records" => recs,
        "struct_definitions" => Dict{String,Any}(
            # Records of the library that hold a system struct by value.
            "conn" => _pr_rec(20, _pr_member("fd", "Cint", "int", 0, 4), _pr_member("peer", "sockaddr_in", "sockaddr_in", 4, 16)),
            "conns" => _pr_rec(32, _pr_member("peers", "NTuple{2, sockaddr_in}", "sockaddr_in[2]", 0, 32)),
            "anyaddr" => _pr_rec(16, _pr_member("a", "sockaddr_in", "sockaddr_in", 0, 16), _pr_member("n", "Cint", "int", 0, 4); kind = "union"),
            "own" => _pr_rec(8, _pr_member("a", "Cint", "int", 0, 4), _pr_member("b", "Cint", "int", 4, 4))),
        "functions" => vcat(Any[
            _pr_fn("addr_make", (("port", "Cint", "int"), ("out", "Ptr{sockaddr_in}", "sockaddr_in*"))),
            _pr_fn("mutex_init", (("m", "Ptr{mutex_t}", "mutex_t*"),)),
            _pr_fn("stat", (("p", "Ptr{UInt8}", "const char*"), ("out", "Ptr{stat}", "stat*"))),
            _pr_fn("bits_set", (("b", "Ptr{bits}", "bits*"),)),
            _pr_fn("guard_use", (("g", "Ptr{guard}", "guard*"),)),
            _pr_fn("itimer_use", (("g", "Ptr{itimer}", "itimer*"),)),
            _pr_fn("tag_use", (("t", "Ptr{nothrow_t}", "const nothrow_t*"),)),
            _pr_fn("ctx_use", (("c", "Ptr{ctx}", "ctx*"),)),
            _pr_fn("conn_open", (("c", "Ptr{conn}", "conn*"), ("d", "Ptr{conns}", "conns*"), ("e", "Ptr{anyaddr}", "anyaddr*"), ("o", "Ptr{own}", "own*")))],
            extra))
end

function _pr_generate(lang::Symbol, md)
    dir = mktempdir()
    toml = joinpath(dir, "replibuild.toml")
    write(toml, """
    [project]
    name = "pointeesynth"
    root = "$(escape_string(dir))"
    [wrap]
    language = "$lang"
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(toml)
    sanitize = _PR_W._type_sanitizer(lang)
    _PR_W._adopt_pointee_records!(md, sanitize, lang)
    gen = lang === :c ? _PR_W.generate_introspective_module_c : _PR_W.generate_introspective_module_cpp
    return redirect_stdout(devnull) do
        first(_PR_W._screened_generations(md, sanitize; what = "PointeeSynth") do m
            r = Base.invokelatest(gen, cfg, _PR_LIB, m, "PointeeSynth", _PR_W.create_type_registry(cfg), true)
            (r isa Tuple ? String(first(r)) : String(r), nothing)
        end)[1]
    end
end
_pr_struct(code, n) = (m = match(Regex("^(?:mutable )?struct $n\\n.*?^end\$", "ms"), code); m === nothing ? nothing : m.match)

@testset "$lang wrapper" for lang in (:c, :cpp)
    code = _pr_generate(lang, _pr_metadata())
    ex = Meta.parseall(code)
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)
    @test _PR_W._assert_wrapper_loadable(code, "PointeeSynth") === nothing
    host = Module(:PointeeHost)
    Base.include_string(host, code)
    M = Base.invokelatest(getfield, host, :PointeeSynth)
    T(n) = Base.invokelatest(getfield, M, n)
    call(f, args...; kw...) = Base.invokelatest(f, args...; kw...)

    # Real storage, in every spelling.
    for (n, size) in (:sockaddr_in => 16, :stat => 32, :mutex_t => 40, :in_addr => 4, :timespec => 16)
        t = T(n)
        @test (n, isbitstype(t), sizeof(t), call(M.struct_size, n)) == (n, true, size, size)
        r = Ref(call(t))
        @test sizeof(r) == size && _pr_ptr(t, r) != 0 && _pr_ptr(t, Vector{t}(undef, 2)) != 0 && _pr_ptr(t, Ref{t}()) != 0
    end
    @test fieldnames(T(:sockaddr_in)) == (:sin_family, :sin_port, :sin_addr, :sin_zero)
    @test fieldtype(T(:stat), :st_atim) === T(:timespec)
    # C's `struct stat` and `stat`: the type, and the function under the name it had.
    @test T(:stat) isa DataType && call(hasmethod, T(:stat), Tuple{}) && !call(hasmethod, T(:stat_), Tuple{})
    @test call(hasmethod, T(:stat_), Tuple{String,Any})
    @test !occursin(r"^export .*\bstat\b"m, code)              # Base exports one

    # No layout: no value, a size where the build read one, and the tag a value.
    sizes = Dict(:guard => 8, :itimer => 8)
    lang === :cpp && (sizes[:bits] = 4)                         # a bitfield record is mutable there
    for (n, size) in sizes
        @test T(n) <: _PR_N.Record && _PR_N.byte_size(T(n)) == size && call(M.struct_size, n) == size
        @test_throws ArgumentError call(T(n))
        @test_throws ArgumentError Ref{T(n)}()
    end
    @test T(:ctx) <: _PR_N.Record && _PR_N.byte_size(T(:ctx)) == 0
    @test_throws ArgumentError call(T(:ctx))
    @test call(T(:nothrow_t)) isa T(:nothrow_t) && !(T(:nothrow_t) <: _PR_N.Record)
    lang === :c && @test isbitstype(T(:bits)) && sizeof(T(:bits)) == 4
    kinds = _PR_W._emitted_type_kinds(code)
    @test kinds["ctx"] == "placeholder" && kinds["guard"] == "placeholder" && kinds["nothrow_t"] == "placeholder"
    @test kinds["sockaddr_in"] == "struct"

    # A record of the library is the struct it was, bytes included.
    before = _pr_generate(lang, _pr_metadata(laid = false))
    for n in ("conn", "conns", "anyaddr", "own")
        @test _pr_struct(code, n) !== nothing
        @test _pr_struct(code, n) == _pr_struct(before, n)
    end
    @test T(:conn) isa DataType && sizeof(T(:conn)) == 20
    # ...and so is every function's signature.
    signatures(c) = [m.match for m in eachmatch(r"^function (?:addr_make|stat|stat_|conn_open|[a-z]+_(?:init|set|use))\(.*$"m, c)]
    @test length(signatures(before)) == 9 && [x for x in signatures(before) if !(x in signatures(code))] == String[]
end

@testset "a name the library uses is the library's" begin
    recs(md, lang = :c) = _PR_W._adopt_pointee_records!(md, _PR_W._type_sanitizer(lang), lang)
    @test recs(_pr_metadata()) == ["bits", "in_addr", "mutex_t", "sockaddr_in", "stat", "timespec"]
    # A bitfield record is a mutable struct in C++.
    @test recs(_pr_metadata(), :cpp) == ["in_addr", "mutex_t", "sockaddr_in", "stat", "timespec"]
    # What a struct holds is a type the wrapper did not have: a function, a
    # global, an enumerator and a type of the headers of its name keep it.
    @test !("in_addr" in recs(_pr_metadata(extra = Any[_pr_fn("in_addr", ())])))
    md = _pr_metadata(); md["globals"]["in_addr"] = Dict{String,Any}("julia_type" => "Cint", "c_type" => "int")
    @test !("in_addr" in recs(md)) && "sockaddr_in" in keys(md["struct_definitions"])
    md = _pr_metadata(); md["struct_definitions"]["__enum__E"] = Dict{String,Any}("enumerators" => Any[Dict{String,Any}("name" => "in_addr", "value" => 1)])
    @test !("in_addr" in recs(md))
    md = _pr_metadata(); md["header_enums"] = Dict("timespec" => [("A", 1)], "F" => [("in_addr", 2)])
    @test recs(md) == ["bits", "mutex_t", "sockaddr_in", "stat"]
    # The holder has its bytes there.
    code = _pr_generate(:c, (m = _pr_metadata(extra = Any[_pr_fn("in_addr", ())]); m))
    @test occursin("sin_addr::NTuple{4, UInt8}", _pr_struct(code, "sockaddr_in")) && !occursin("struct in_addr", code) && occursin("function in_addr()", code)
    without(jt, ct) = (m = _PR_W._member_without(_pr_member("m", jt, ct, 0, 8), ==("timer")); (m["julia_type"], m["c_type"]))
    @test without("Ptr{timer}", "timer*") == ("Ptr{Cvoid}", "void*")
    @test without("NTuple{2, timer}", "timer[2]") == ("NTuple{8, UInt8}", "unsigned char[8]")
    @test without("Ptr{other}", "other*") == ("Ptr{other}", "other*") && without("Cint", "int") == ("Cint", "int")
    # One a signature names was a type already.
    @test "stat" in recs(_pr_metadata(extra = Any[_pr_fn("stat", ())]))
    md = _pr_metadata(); own = md["struct_definitions"]["own"]; md["struct_definitions"]["stat"] = own
    @test !("stat" in recs(md)) && md["struct_definitions"]["stat"] === own
    # Metadata from an older build says nothing of them.
    md = _pr_metadata(); delete!(md, "pointee_records")
    @test recs(md) == String[]
    for lang in (:c, :cpp)
        old = _pr_metadata(); delete!(old, "pointee_records")
        code = _pr_generate(lang, old)
        @test occursin("\nstruct sockaddr_in <: RepliBuild.NoLayout.Record;", code) && !occursin("NoLayout.byte_size", code)
    end
end

@testset "one type across a graph" begin
    row(kind; pointee = false) = pointee ? Dict{String,Any}("kind" => kind, "pointee" => true, "julia_name" => "timespec") :
                                           Dict{String,Any}("kind" => kind, "julia_name" => "timespec")
    lib(mod, r, md) = _PR_W._earlier_library(mod, Dict{String,Any}("types" => Dict{String,Any}("timespec" => r)), md, "lib$mod.so")
    pointing = lib("A", merge(row("struct"; pointee = true), Dict{String,Any}("scopes" => Any[""])), _pr_metadata())
    # The owner's definition is found where the build put it, and stays marked.
    @test _PR_W._owner_entry(_pr_metadata(), "timespec", row("struct"; pointee = true))["pointee"] == true
    # It owns the type for a library that only points at one, never for one with
    # a definition of its own, and never beside a library that has one.
    @test isempty(_PR_W._emitted_by(Any[pointing], "timespec"))
    @test length(_PR_W._emitted_by(Any[pointing], "timespec"; pointees = true)) == 1
    holding = lib("B", row("struct"), Dict{String,Any}())
    @test [o[1].mod for o in _PR_W._emitted_by(Any[pointing, holding], "timespec"; pointees = true)] == ["B"]
    here = _pr_metadata(); _PR_W._adopt_pointee_records!(here, _PR_W._type_sanitizer(:c), :c)
    for d in values(here["pointee_records"]); haskey(d, "definition") && (d["definition"]["scopes"] = Any[""]); end
    here["struct_definitions"]["timespec"]["scopes"] = Any[""]
    (imports, _) = _PR_W._resolve_type_imports(here, Any[pointing]; pe = false)
    @test haskey(imports, "timespec") && imports["timespec"]["module"] == "A"
    @test isempty(_PR_W._type_imports_file(imports)["imports"])       # nothing for the thunks
end
