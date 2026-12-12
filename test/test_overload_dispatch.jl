#!/usr/bin/env julia
# test/test_overload_dispatch.jl — overloads of one name whose Julia methods
# let an argument reach a C++ function other than the one C++ calls
# (2026-12-11).
#
# Two rules:
#   * `_receiver_overload_positions`: where a member function takes its
#     object, a static or free function of the same name and as many
#     arguments takes no untyped pointer (`_untyped_pointer_dropped`). A
#     `std::string` parameter's spelling also takes a `Ptr{Cvoid}`, more
#     specifically than the member's `::Any` receiver, and POCO's
#     `RegularExpression::match(re, s)` ran the static `match(subject,
#     pattern)` with the object read as a `std::string`;
#   * `_dedup_method_chunks(…; distinct)`: two C++ functions of one Julia
#     signature that read an argument as different C++ types
#     (`_crossing_identities`, `_crossings_differ`) are neither bound; one
#     method raises, naming them. tinygltf's `Value(const Array&)` was kept for
#     `Value(const Object&)` and read a `std::map` as a `std::vector`.
#
# No toolchain: the helpers on synthetic rows, the dedup on synthetic chunks,
# then the C++ generator on synthetic metadata. The live calls are devtests'
# test_overload_dispatch_live.jl.
#
# Negative checks: make `_receiver_overload_positions` return an empty Dict
# and "where another overload takes its receiver" and "a static's string
# beside the member's object" fail; make `_crossings_differ` return `false`
# and "what a function reads each argument as" and "the wrapper binds
# neither container overload" fail.

using Test
using Libdl
using RepliBuild

const _OD_W = RepliBuild.Wrapper

const _OD_STR = "basic_string<char, std::char_traits<char>, std::allocator<char> >"
const _OD_VEC = "vector<od::Node, std::allocator<od::Node> >"
const _OD_MAP = "map<int, od::Node, std::less<int>, std::allocator<std::pair<const int, od::Node> > >"

function _od_func(name, mangled, demangled, params; class = "od::RE", method = true, static = false,
                  ret = ("int", "Cint"))
    return Dict{String,Any}(
        "name" => name, "mangled" => mangled, "demangled" => demangled,
        "class" => class, "is_method" => method, "is_vararg" => false, "is_noexcept" => false,
        "exported" => true, "has_object_pointer" => method && !static,
        "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j) for (n, c, j) in params],
        "return_type" => Dict{String,Any}("c_type" => ret[1], "julia_type" => ret[2]))
end

const _OD_THIS = ("this", "const RE*", "Ptr{RE}")
const _OD_S = ("subject", "const $_OD_STR&", "Ref{$_OD_STR}")
const _OD_P = ("pattern", "const $_OD_STR&", "Ref{$_OD_STR}")

# RegularExpression::match(const std::string&) const, and the static
# match(const std::string&, const std::string&).
_od_member() = _od_func("match", "_ZNK2od2RE5matchERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE",
                        "od::RE::match(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > const&) const",
                        [_OD_THIS, _OD_S])
_od_static() = _od_func("match", "_ZN2od2RE5matchERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEES8_",
                        "od::RE::match(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > const&, " *
                        "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > const&)",
                        [_OD_S, _OD_P]; static = true)

@testset "overloads Julia's dispatch must not mix up" begin

    @testset "an untyped pointer leaves a Union" begin
        d = _OD_W._untyped_pointer_dropped
        @test d("Union{AbstractString, Ptr{Cvoid}, RepliBuild.STLWrappers.CppString}") ==
              "Union{AbstractString, RepliBuild.STLWrappers.CppString}"
        @test d("Union{Vector{Int32}, Ptr{Cvoid}, NTuple{24, UInt8}}") == "Union{Vector{Int32}, NTuple{24, UInt8}}"
        @test d("Union{Ptr{Nothing}, AbstractString}") == "Union{AbstractString}"
        # nothing else moves: a typed pointer, `Any`, a bare pointer, a Union without one
        for s in ("Any", "Ptr{Cvoid}", "Integer", "Union{Ptr{RE}, Ref{RE}}", "Union{AbstractString, Cstring}")
            @test d(s) == s
        end
        @test Meta.parse(d(_OD_W._STD_STRING_PARAM)) isa Expr
    end

    @testset "where another overload takes its receiver" begin
        pos(fs) = _OD_W._receiver_overload_positions(fs, Set{String}())
        m, s = _od_member(), _od_static()
        # the static's first argument faces the member's object; the member has none
        @test pos(Any[m, s]) == Dict(s["mangled"] => Set([1]))
        @test pos(Any[s, m]) == pos(Any[m, s])
        # a receiver the loop injects (no `this` listed) is one too
        mi = deepcopy(m); popfirst!(mi["parameters"]); mi["has_object_pointer"] = true
        @test pos(Any[mi, s]) == Dict(s["mangled"] => Set([1]))
        # another number of arguments, another name, no member at all: nothing
        s3 = _od_func("match", "_ZN2od2RE5matchE3", "od::RE::match(a, b, c)", [_OD_S, _OD_P, ("o", "int", "Cint")]; static = true)
        @test isempty(pos(Any[m, s3]))
        @test isempty(pos(Any[m, _od_func("find", "_ZN2od2RE4findE", "od::RE::find(a, b)", [_OD_S, _OD_P]; static = true)]))
        @test isempty(pos(Any[s, s3]))
        # two members: a receiver beside a receiver is not this
        m2 = _od_func("match", "_ZNK2od2RE5matchEi", "od::RE::match(int) const", [_OD_THIS, ("o", "int", "Cint")])
        @test isempty(pos(Any[m, m2]))
    end

    @testset "the parameters of a demangled name" begin
        p = _OD_W._demangled_param_types
        @test p("od::size_of(std::map<int, od::Node, std::less<int> > const&)") == ["std::map<int, od::Node, std::less<int> > const&"]
        @test p("od::RE::match(std::string const&, unsigned long) const") == ["std::string const&", "unsigned long"]
        @test p("f()") == String[] && p("f(void)") == String[]
        @test p("od::A::operator()(int, int (*)(int, char)) const &") == ["int", "int (*)(int, char)"]
        @test p("f(int) noexcept") == ["int"]
        @test p("g") === nothing
    end

    @testset "what a function reads each argument as" begin
        cct = (jt, ct) -> String(jt)
        ids(fs; concrete = _OD_W._concrete_ctype) = _OD_W._crossing_identities(fs, Set{String}(), cct; concrete)
        differ(a, b; kw...) = (t = ids(Any[a, b]; kw...); _OD_W._crossings_differ(t[a["mangled"]], t[b["mangled"]]))
        free(m, dem, params) = _od_func("size_of", m, dem, params; class = "od", static = true)
        vec = free("_v", "od::size_of(std::vector<od::Node, std::allocator<od::Node> > const&)", [("a", "const $_OD_VEC&", "Ref{$_OD_VEC}")])
        map = free("_m", "od::size_of(std::map<int, od::Node, std::less<int> > const&)", [("o", "const $_OD_MAP&", "Ref{$_OD_MAP}")])
        vecp = free("_vp", "od::size_of(std::vector<od::Node, std::allocator<od::Node> >*)", [("a", "$_OD_VEC*", "Ptr{$_OD_VEC}")])
        void = free("_vd", "od::size_of(void const*)", [("p", "const void*", "Ptr{Cvoid}")])
        @test ids(Any[vec])["_v"] == [(false, "std::vector<od::Node,std::allocator<od::Node>>")]
        # a map is no vector
        @test differ(vec, map)
        # `const T&` and `T*` read one `T`; a `void*` reads anything
        @test !differ(vec, vecp)
        @test !differ(vec, void) && !differ(map, void)
        # integers by the width they are on this host: `int` and `long` are one on LLP64
        i = free("_i", "od::size_of(int)", [("n", "int", "Cint")])
        l = free("_l", "od::size_of(long)", [("n", "long", "Clong")])
        @test differ(i, l; concrete = t -> get(Dict("Cint" => "Int32", "Clong" => "Int64"), t, t))
        @test !differ(i, l; concrete = t -> get(Dict("Cint" => "Int32", "Clong" => "Int32"), t, t))
        # a `char*` of either sign is one
        @test !differ(free("_c", "od::size_of(char const*)", [("s", "const char*", "Cstring")]),
                      free("_u", "od::size_of(unsigned char*)", [("s", "unsigned char*", "Ptr{UInt8}")]))
        # two receivers are never compared (a base's and a derived class's destructor entries)
        d1 = _od_func("~RE", "_ZN2od2RED2Ev", "od::RE::~RE()", [("this", "RE*", "Ptr{RE}")])
        d2 = _od_func("~RE", "_ZN2od4BaseD2Ev", "od::Base::~Base()", [("this", "Base*", "Ptr{Base}")]; class = "od::Base")
        @test !differ(d1, d2)
        # a receiver beside a parameter: the object, or a pointer to its class
        mem = _od_func("twin", "_ZN2od2RE4twinEv", "od::RE::twin()", [("this", "RE*", "Ptr{RE}")])
        @test !differ(mem, _od_func("twin", "_ZN2od2RE4twinEPS0_", "od::RE::twin(od::RE*)", [("r", "RE*", "Ptr{RE}")]; static = true))
        @test differ(mem, _od_func("twin", "_ZN2od2RE4twinEPNS_4GoneE", "od::RE::twin(od::Gone*)", [("g", "Gone*", "Ptr{Gone}")]; static = true))
        # different lengths are not one signature: never compared
        @test !_OD_W._crossings_differ([(false, "a")], [(false, "b"), (false, "c")])
    end

    @testset "the dedup binds neither of two that read different types" begin
        chunk(sym, sig) = "\"\"\"\n- Mangled symbol: `$sym`\n\"\"\"\nfunction $sig\n    1\nend\n"
        a = chunk("_A", "od_size_of(a::Any)")
        b = chunk("_B", "od_size_of(o::Any)")
        c = chunk("_C", "od_size_of(p::Any)")
        other = chunk("_O", "od_other(x::Integer)")
        trap = "\"\"\"\n- Mangled symbol: `_T`\n\"\"\"\nfunction od_size_of(t::Any)\n    Base.error(\"ABI Safety Trap: no\")\nend\n"
        reads = Dict("_A" => "vector", "_B" => "map", "_C" => "vector", "_T" => "set")
        distinct = (x, y) -> reads[x] != reads[y]
        # the default asks nothing: the last definition is kept, as before
        @test _OD_W._dedup_method_chunks([a, b, other]) == [b, other]
        # with the question: neither, and one method that raises naming both
        kept = _OD_W._dedup_method_chunks([a, b, other]; distinct, describe = s -> "size_of<$s>")
        @test kept[1] == other && length(kept) == 2
        stub = kept[2]
        @test _OD_W._is_trap_chunk(stub)
        @test _OD_W._method_sig_keys(stub) == ["od_size_of(Any)"]
        @test occursin("size_of<_A>; size_of<_B>", stub) && occursin("[wrap.rename]", stub) && occursin("_A, _B", stub)
        mod = Module()
        Core.eval(mod, Meta.parseall(stub))
        err = try Base.invokelatest(mod.od_size_of, Ptr{Cvoid}(0)); nothing catch e; e end
        @test err isa ErrorException && occursin("FFI Safety Trap: cannot call 'od_size_of'", err.msg)
        # one that reads the same as the kept one goes with it: nothing stands for the others
        kept = _OD_W._dedup_method_chunks([c, b, a]; distinct)
        @test length(kept) == 1 && _OD_W._is_trap_chunk(kept[1])
        @test occursin("_A, _B, _C", kept[1])
        # two that read the same: the dedup as it was
        @test _OD_W._dedup_method_chunks([a, c, other]; distinct) == [c, other]
        # a trap stub is not asked: the callable is kept beside it, as before
        @test _OD_W._dedup_method_chunks([a, trap]; distinct) == [a]
        # signatures that differ are untouched
        @test _OD_W._dedup_method_chunks([a, other]; distinct) == [a, other]
    end

    @testset "where the shared-name rule meets this one" begin
        # Two different C++ names come out as one Julia name and signature
        # (`od::size_of` and a global `od_size_of`, both `od_size_of(::Any)`):
        # `_refuse_shared_names!` gives the name to the global, whose own
        # spelling it is, and runs first. The member it left out reads a
        # vector where the keeper reads a map, and must not turn the keeper
        # into a refusal stub. Where the keeper has an overload of its own
        # that reads a third type, the two are refused, and only they are named.
        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "bothrules"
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
        libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
        VEC = "vector<od::Node, std::allocator<od::Node> >"
        MAP = "map<int, od::Node, std::less<int>, std::allocator<std::pair<const int, od::Node> > >"
        SET = "set<int, std::less<int>, std::allocator<int> >"
        member(name, m, dem, c) = _od_func(name, m, dem, [("a", "const $c&", "Ref{$c}")]; class = "od", static = true)
        glob(name, m, dem, c) = _od_func(name, m, dem, [("a", "const $c&", "Ref{$c}")]; class = "", method = false)
        functions = Any[
            member("size_of", "_ZN2od7size_ofERKSt6vectorINS_4NodeESaIS1_EE",
                   "od::size_of(std::vector<od::Node, std::allocator<od::Node> > const&)", VEC),
            glob("od_size_of", "_Z10od_size_ofRKSt3mapIiN2od4NodeESt4lessIiESaISt4pairIKiS1_EEE",
                 "od_size_of(std::map<int, od::Node, std::less<int>, std::allocator<std::pair<int const, od::Node> > > const&)", MAP),
            member("count_of", "_ZN2od8count_ofERKSt6vectorINS_4NodeESaIS1_EE",
                   "od::count_of(std::vector<od::Node, std::allocator<od::Node> > const&)", VEC),
            glob("od_count_of", "_Z11od_count_ofRKSt3mapIiN2od4NodeESt4lessIiESaISt4pairIKiS1_EEE",
                 "od_count_of(std::map<int, od::Node, std::less<int>, std::allocator<std::pair<int const, od::Node> > > const&)", MAP),
            glob("od_count_of", "_Z11od_count_ofRKSt3setIiSt4lessIiESaIiEE",
                 "od_count_of(std::set<int, std::less<int>, std::allocator<int> > const&)", SET),
        ]
        meta = Dict{String,Any}("functions" => functions, "globals" => Dict{String,Any}(),
                                "struct_definitions" => Dict{String,Any}(), "record_abi" => Dict{String,Any}())
        code = redirect_stdout(devnull) do
            _OD_W.generate_introspective_module_cpp(cfg, libref, meta, "BothRules", _OD_W.create_type_registry(cfg), true)[1]
        end
        @test !any(a -> a isa Expr && a.head in (:incomplete, :error), Meta.parseall(code).args)
        body(name) = (m = match(Regex("\\nfunction " * name * "\\([^\\n]*\\n(.*?)\\nend\\n", "s"), code);
                      m === nothing ? "no function $name" : String(m.captures[1]))
        heads(name) = [String(m.captures[1]) for m in eachmatch(Regex("\\nfunction " * name * "\\(([^\\n]*)\\)\\n"), code)]
        # the keeper is bound, and calls its own function: no stub for what the name rule left out
        @test length(heads("od_size_of")) == 1
        @test occursin("_Z10od_size_ofRKSt3map", body("od_size_of"))
        @test !occursin("Safety Trap", body("od_size_of"))
        @test !occursin("_ZN2od7size_ofERKSt6vector", code)
        # the keeper's own overload reading another type: both refused, the member not named
        @test length(heads("od_count_of")) == 1
        b = body("od_count_of")
        @test occursin("FFI Safety Trap: cannot call 'od_count_of'", b)
        @test occursin("od_count_of(std::map<int", b) && occursin("od_count_of(std::set<int", b)
        @test !occursin("od::count_of", b)
        @test allunique(_OD_W._method_sig_keys(code))
        @test _OD_W._assert_no_duplicate_methods(code, "BothRules") === nothing
    end

    @testset "a forwarder of an earlier name is no party to the refusal" begin
        # `_underscore_legacy_aliases` writes "The earlier name of …" with no
        # `Mangled symbol` line: it names no function, so `distinct`, however
        # it answers, never refuses through it.
        fn = "\"\"\"\n- Mangled symbol: `_ZN2ns2f_Ev`\n\"\"\"\nfunction ns_f_(a::Any)\n    1\nend\n"
        fw = _OD_W._legacy_forwarders(fn, "ns_f_", "ns_f")
        @test fw !== nothing && occursin("The earlier name of `ns_f_`", fw)
        @test _OD_W._chunk_mangled_symbol(fw) == "<unknown symbol>"
        other = "\"\"\"\n- Mangled symbol: `_ZN2ns1gEv`\n\"\"\"\nfunction ns_f(b::Any)\n    2\nend\n"
        # the forwarder and the other function collide; the generator's question
        # (`_crossing_identities` has no entry for an unknown symbol) is false there
        ids = Dict("_ZN2ns1gEv" => [(false, "B")], "_ZN2ns2f_Ev" => [(false, "A")])
        gen_distinct = (a, b) -> haskey(ids, a) && haskey(ids, b) && _OD_W._crossings_differ(ids[a], ids[b])
        @test !gen_distinct("<unknown symbol>", "_ZN2ns1gEv") && !gen_distinct("_ZN2ns1gEv", "<unknown symbol>")
        kept2 = _OD_W._dedup_method_chunks([fn, fw, other]; distinct = gen_distinct)
        @test fn in kept2 && !any(_OD_W._is_trap_chunk, kept2)
    end

    @testset "the wrapper" begin
        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "overloaddispatch"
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
        libref = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
        leaf(path, ct, off) = Dict{String,Any}("path" => path, "c_type" => ct, "offset" => off, "size" => 8)
        strlay = Dict{String,Any}("char_type" => "char", "destructor" => "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEED4Ev",
                                  "constructor" => "_ZNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEC4EPKcmRKS3_",
                                  "leaves" => Any[leaf("_M_dataplus._M_p", "char*", 0), leaf("_M_string_length", "size_t", 8)])
        rec(name) = Dict{String,Any}("name" => name, "kind" => "class", "byte_size" => "0x40",
                                     "members" => Any[Dict{String,Any}("name" => "v", "c_type" => "int", "julia_type" => "Cint",
                                                                       "offset" => "0x0", "size" => 4)])
        free(m, dem, params) = _od_func("size_of", m, dem, params; class = "od", static = true)
        functions = Any[
            _od_member(), _od_static(),
            # a static that faces no member: its string keeps the untyped pointer
            _od_func("find", "_ZN2od2RE4findERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEE",
                     "od::RE::find(std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> > const&)",
                     [_OD_S]; static = true),
            free("_ZN2od7size_ofERKSt6vectorINS_4NodeESaIS1_EE",
                 "od::size_of(std::vector<od::Node, std::allocator<od::Node> > const&)", [("a", "const $_OD_VEC&", "Ref{$_OD_VEC}")]),
            free("_ZN2od7size_ofERKSt3mapIiNS_4NodeESt4lessIiESaISt4pairIKiS1_EEE",
                 "od::size_of(std::map<int, od::Node, std::less<int>, std::allocator<std::pair<int const, od::Node> > > const&)",
                 [("o", "const $_OD_MAP&", "Ref{$_OD_MAP}")]),
        ]
        meta = Dict{String,Any}(
            "functions" => functions, "globals" => Dict{String,Any}(),
            "struct_definitions" => Dict{String,Any}("RE" => rec("RE")),
            "record_abi" => Dict{String,Any}(_OD_STR => Dict{String,Any}("pass" => "reference", "byte_size" => "0x20",
                                                                         "string_layout" => strlay)))
        gen() = (res = _OD_W.generate_introspective_module_cpp(cfg, libref, deepcopy(meta), "OverloadDispatch",
                                                               _OD_W.create_type_registry(cfg), true);
                 res isa Tuple ? String(first(res)) : String(res))
        code = gen()
        heads(name) = sort!([String(m.captures[1]) for m in eachmatch(Regex("^function " * name * "\\(([^\\n]*?)\\)(?:::[^\\n]*)?\$", "m"), code)])
        ex = Meta.parseall(code)
        @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)

        @testset "a static's string beside the member's object" begin
            h = heads("od_RE_match")
            @test length(h) == 2
            # the static's first argument takes no untyped pointer: that is the object
            @test "subject::Union{AbstractString, RepliBuild.STLWrappers.CppString}, pattern::$(_OD_W._STD_STRING_PARAM)" in h
            # the member's receiver and its own string are what they were
            @test "this::Any, subject::$(_OD_W._STD_STRING_PARAM)" in h
            # a static no member faces keeps it
            @test heads("od_RE_find") == ["subject::$(_OD_W._STD_STRING_PARAM)"]
            # Julia sends each argument where C++ does
            mod = Module()
            Core.eval(mod, :(module STLWrappers; struct CppString end; end))
            Core.eval(mod, :(const RepliBuild = $(mod)))
            for s in h
                Core.eval(mod, Meta.parse("f($s) = $(repr(startswith(s, "this") ? :member : :static))"))
            end
            f = mod.f
            @test Base.invokelatest(f, Ptr{Cvoid}(1), "x") === :member
            @test Base.invokelatest(f, Ptr{Int}(1), "x") === :member
            @test Base.invokelatest(f, "x", "y") === :static
            @test Base.invokelatest(f, "x", Ptr{Cvoid}(1)) === :static
        end

        @testset "the wrapper binds neither container overload" begin
            h = heads("od_size_of")
            @test h == ["arg1::Any"]
            m = match(r"\nfunction od_size_of\(arg1::Any\)\n(.*?)\nend\n"s, code)
            @test m !== nothing && occursin("FFI Safety Trap: cannot call 'od_size_of'", m.captures[1])
            @test occursin("od::size_of(std::map<int", m.captures[1]) && occursin("od::size_of(std::vector<od::Node", m.captures[1])
            # the thunk of neither is named anywhere
            @test !occursin("_ZN2od7size_ofERKSt6vectorINS_4NodeESaIS1_EE_thunk", code)
            @test !occursin("_ZN2od7size_ofERKSt3mapIiNS_4NodeESt4lessIiESaISt4pairIKiS1_EEE_thunk", code)
            @test allunique(_OD_W._method_sig_keys(code))
            @test _OD_W._assert_no_duplicate_methods(code, "OverloadDispatch") === nothing
        end
    end
end
