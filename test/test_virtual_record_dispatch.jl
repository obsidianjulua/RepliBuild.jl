# =============================================================================
# Virtual calls a vtable call in a thunk does not carry (library-free, CI-safe)
#
# `jlcs.vcall` carries scalars and pointers only. A virtual member taking or
# returning a record by value had a thunk calling its symbol, which runs the
# class's own version whatever the object is (simdjson's
# `get_active_implementation()->name()` gave the base class's name), and a
# pure one with such a signature had nothing to call. The build's forced unit
# now makes the call: one function per such member in namespace
# `replibuild_virtual`, returning `self->f(args…)`, which C++ dispatches
# through the vtable.
#
# Here, over the vendored dump test_pure_virtual_methods.jl reads
# (test/fixtures/pure_virtual.readelf.txt; `pv::Animal` declares `Span span()
# const = 0` and `int weigh(Span) const = 0` beside scalar virtuals):
#
#   * which members the thunk generator calls by symbol given a slot
#     (`JLCSIRGenerator.static_virtual_call`), and so which get a row
#     (`Compiler._virtual_dispatch_plan`), with what is left out;
#   * each row's one line in the unit, traced back to its row, and the unit
#     of a package with no such member unchanged;
#   * the identity a surviving function takes (`virtual_dispatch`);
#   * the wrapper: the member's name bound to the function, the member's
#     own row left out, and a virtual still called by symbol named in its
#     docstring and the wrap report.
#
# test_virtual_record_dispatch_live.jl builds test/virtual_record_test.
# =============================================================================

using Test
using RepliBuild
using Libdl
using Logging

const _VR_C = RepliBuild.Compiler
const _VR_G = RepliBuild.JLCSIRGenerator
const _VR_W = RepliBuild.Wrapper
const _VR_LIB = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))
const _VR_DUMP = read(joinpath(@__DIR__, "fixtures", "pure_virtual.readelf.txt"), String)
const _VR_HEADER = "/src/pv/include/pv.h"

# The library's symbols as test_pure_virtual_methods.jl lists them.
const _VR_SYMBOLS = Dict{String,Any}[Dict{String,Any}("mangled" => m, "demangled" => d) for (m, d) in (
    ("_ZN2pv6AnimalC2Ei", "pv::Animal::Animal(int)"),
    ("_ZN2pv6AnimalD0Ev", "pv::Animal::~Animal()"), ("_ZN2pv6AnimalD1Ev", "pv::Animal::~Animal()"),
    ("_ZNK2pv6Animal4legsEv", "pv::Animal::legs() const"),
    ("_ZN2pv3DogC1Ev", "pv::Dog::Dog()"),
    ("_ZNK2pv3Dog4nameEv", "pv::Dog::name() const"),
    ("_ZNK2pv3Dog5speedEd", "pv::Dog::speed(double) const"),
    ("_ZN2pv5ShapeC2Ev", "pv::Shape::Shape()"),
    ("_ZNK2pv4Poly5sidesEv", "pv::Poly::sides() const"),
    ("_ZNK2pv6Square4areaEv", "pv::Square::area() const"),
    ("_ZNK2pv4Base3tagEv", "pv::Base::tag() const"),
)]

# The metadata of the first extraction: the parser's tables with a header for
# every record (the vendored unit declares its classes in its `.cpp`), the
# pure virtuals' rows in front of the symbols' rows.
function _vr_metadata()
    (fns, structs, _, _, rabi) = with_logger(NullLogger()) do
        _VR_C.parse_dwarf_dump(_VR_DUMP)
    end
    for (_, d) in structs
        d isa AbstractDict && (d["decl_files"] = [_VR_HEADER])
    end
    plan = _VR_C._vtable_only_plan(structs, rabi, _VR_SYMBOLS, fns)
    functions = Any[]
    append!(functions, _VR_C._vtable_only_function_rows(plan, fns))
    for row in _VR_C.parse_function_signatures(_VR_SYMBOLS)
        key = haskey(fns, row["mangled"]) ? row["mangled"] : _VR_C._structor_dwarf_key(row["mangled"], fns)
        key === nothing && error("no DIE for $(row["mangled"]): the fixture and the symbol list have drifted")
        info = fns[key]
        row["return_type"] = Dict{String,Any}("c_type" => info["c_type"], "julia_type" => info["julia_type"],
                                              "size" => info["size"])
        row["parameters"] = Any[Dict{String,Any}(p) for p in info["parameters"]]
        row["return_type_source"] = row["parameters_source"] = "dwarf"
        row["is_vararg"] = false
        row["is_noexcept"] = false
        push!(functions, row)
    end
    return Dict{String,Any}("functions" => functions, "struct_definitions" => structs, "record_abi" => rabi,
                            "globals" => Dict{String,Any}(), "language" => "c++", "vtable_methods" => plan)
end

function _vr_plan(meta; exclude = String[], first_id = 0)
    raii = _VR_G._collect_class_raii(meta)
    sd, ra = meta["struct_definitions"], meta["record_abi"]
    return _VR_C._virtual_dispatch_plan(sd, ra, meta["functions"], exclude; first_id = first_id,
                                        static_call = f -> _VR_G.static_virtual_call(f, sd, ra; class_raii = raii))
end

@testset "Virtual calls a vtable call does not carry" begin
    meta = _vr_metadata()
    rows = Dict(String(f["mangled"]) => f for f in meta["functions"])
    sd, ra = meta["struct_definitions"], meta["record_abi"]

    @testset "the thunk generator's own answer: called by symbol, given a slot" begin
        checked = 0
        for abi in (:sysv, :win64, :aapcs64)
            ask(sym) = _VR_G.static_virtual_call(rows[sym], sd, ra; abi = abi)
            # A record by value, either way: no vtable call carries it.
            @test (abi, ask("_ZNK2pv6Animal4spanEv")) == (abi, true)
            @test (abi, ask("_ZNK2pv6Animal5weighENS_4SpanE")) == (abi, true)
            # Scalars and pointers: a vtable call already.
            for sym in ("_ZNK2pv6Animal4nameEv", "_ZNK2pv6Animal5speedEd", "_ZNK2pv6Animal4legsEv",
                        "_ZNK2pv3Dog4nameEv")
                @test (abi, sym, ask(sym)) == (abi, sym, false)
            end
            checked += 1
        end
        @test checked == 3
        # No thunk at all (a record with no layout): nothing is called.
        opaque = Dict{String,Any}(rows["_ZNK2pv6Animal5weighENS_4SpanE"])
        opaque["parameters"] = Any[opaque["parameters"][1],
                                   Dict{String,Any}("name" => "arg1", "c_type" => "Unseen", "julia_type" => "Any")]
        @test _VR_G.static_virtual_call(opaque, sd, ra) == false
        variadic = merge(Dict{String,Any}(rows["_ZNK2pv6Animal4spanEv"]), Dict{String,Any}("is_vararg" => true))
        @test _VR_G.static_virtual_call(variadic, sd, ra) == false
    end

    @testset "the plan: a row per such member, after the default-argument rows" begin
        plan = _vr_plan(meta; first_id = 7)["candidates"]
        @test [r["symbol"] for r in plan] == ["_ZNK2pv6Animal4spanEv", "_ZNK2pv6Animal5weighENS_4SpanE"]
        @test [r["id"] for r in plan] == [7, 8]
        span = plan[1]
        @test (span["type"], span["name"], span["const"], span["parameters"], span["omitted"], span["virtual"]) ==
              ("pv::Animal", "span", true, String[], 0, true)
        @test span["demangled"] == "pv::Animal::span() const"
        @test span["headers"] == [_VR_HEADER]
        @test plan[2]["parameters"] == plan[2]["full"] == ["pv::Span"]
        # Left out: an excluded symbol; a record with no header; and with no
        # `methods` rows (older metadata), nothing.
        @test [r["symbol"] for r in _vr_plan(meta; exclude = ["*weigh*"])["candidates"]] == ["_ZNK2pv6Animal4spanEv"]
        noheader = deepcopy(meta)
        noheader["struct_definitions"]["Animal"]["decl_files"] = ["/src/pv/pv.cpp"]
        @test isempty(_vr_plan(noheader)["candidates"])
        bare = deepcopy(meta)
        for (_, e) in bare["record_abi"]
            e isa AbstractDict && delete!(e, "methods")
        end
        @test isempty(_vr_plan(bare)["candidates"])
        # Nothing is asked of a member that is not virtual, and an ABI tag is
        # not part of the member's name in source.
        @test _VR_C._without_abi_tags("vr::Shape::name[abi:cxx11]() const") == "vr::Shape::name() const"
    end

    @testset "the unit: one line each, traced to its row" begin
        plan = _vr_plan(meta; first_id = 3)["candidates"]
        span, weigh = plan
        line = _VR_C._default_argument_line(weigh)
        @test line == "namespace replibuild_virtual { auto v4(const pv::Animal* self, replibuild_force::id<pv::Span> a0) " *
                      "-> decltype((void)replibuild_force::nonstatic<pv::Span>::mc(&pv::Animal::weigh), " *
                      "self->weigh(static_cast<replibuild_force::id<pv::Span>&&>(a0))) { return self->weigh(" *
                      "static_cast<replibuild_force::id<pv::Span>&&>(a0)); } }   // _ZNK2pv6Animal5weighENS_4SpanE through the vtable"
        # The probe's twin makes the same call qualified, so its IR names the member.
        probe = _VR_C._default_argument_line(span; probe = true)
        @test occursin(" namespace replibuild_check { __attribute__((used)) static void c3(const pv::Animal* self) " *
                       "{ (void)self->pv::Animal::span(); } }", probe)
        @test !any(l -> occursin('\n', l), (line, probe))
        @test _VR_C._virtual_shim_prefix(4) == "_ZN18replibuild_virtual2v4E"
        @test _VR_C._is_forced_unit_own("_ZN18replibuild_virtual2v4EPKN2pv6AnimalENS0_4SpanE")
        # Rows of both kinds in one list: lines and rows in the same order.
        dflt = Dict{String,Any}("id" => 0, "class" => "Animal", "symbol" => "_ZN2pv6Animal3setEii", "type" => "pv::Animal",
                                "name" => "set", "ctor" => false, "const" => false, "parameters" => ["int"],
                                "full" => ["int", "int"], "omitted" => 1, "headers" => [_VR_HEADER])
        all_rows = Any[dflt, span, weigh]
        text = _VR_C._inline_ctor_unit_text([_VR_HEADER], Any[], Any[], all_rows)
        traced = _VR_C._unit_row_of_line(text)
        @test sort([v for v in values(traced)]) == [(:default, 1), (:default, 2), (:default, 3)]
        lines = split(text, '\n')
        for (ln, (_, k)) in traced
            @test startswith(lines[ln], get(all_rows[k], "virtual", false) == true ?
                             "namespace replibuild_virtual { " : "namespace replibuild_default { ")
        end
        # A unit with no such row is the unit it was: no new text, no row renumbered.
        @test !occursin("replibuild_virtual", _VR_C._inline_ctor_unit_text([_VR_HEADER], Any[], Any[], Any[dflt]))
    end

    @testset "a surviving function stands for the member" begin
        p(name, c) = Dict{String,Any}("name" => name, "c_type" => c, "julia_type" => "Any")
        target = rows["_ZNK2pv6Animal5weighENS_4SpanE"]
        shim = Dict{String,Any}("mangled" => "_ZN18replibuild_virtual2v4EPKN2pv6AnimalENS0_4SpanE", "name" => "weigh",
                                "class" => "pv::Animal", "has_object_pointer" => false, "parameters_source" => "dwarf",
                                "parameters" => Any[p("self", "const Animal*"), p("a0", "Span")])
        fns = Any[target, shim]
        row = Dict{String,Any}("symbol" => "_ZNK2pv6Animal5weighENS_4SpanE", "parameters" => ["pv::Span"],
                               "omitted" => 0, "ctor" => false, "virtual" => true)
        _VR_C._apply_default_argument_identity!(fns, Dict{String,Any}(shim["mangled"] => row))
        @test length(fns) == 2
        @test shim["virtual_dispatch"] == Dict{String,Any}("of" => "_ZNK2pv6Animal5weighENS_4SpanE")
        @test !haskey(shim, "default_arguments")
        @test shim["has_object_pointer"] == true && String(shim["parameters"][1]["name"]) == "this"
        # A member that turns out static is no virtual member: the function goes.
        static_target = merge(Dict{String,Any}(target), Dict{String,Any}("has_object_pointer" => false))
        shim2 = deepcopy(shim)
        delete!(shim2, "virtual_dispatch")
        fns2 = Any[static_target, shim2]
        _VR_C._apply_default_argument_identity!(fns2, Dict{String,Any}(shim2["mangled"] => row))
        @test length(fns2) == 1
    end

    @testset "the wrapper: the member's name, the function's call" begin
        wmeta = deepcopy(meta)
        for (m, of, name, params) in (
                ("_ZN18replibuild_virtual2v0EPKN2pv6AnimalE", "_ZNK2pv6Animal4spanEv", "span", Any[]),
                ("_ZN18replibuild_virtual2v1EPKN2pv6AnimalENS0_4SpanE", "_ZNK2pv6Animal5weighENS_4SpanE", "weigh",
                 Any[rows["_ZNK2pv6Animal5weighENS_4SpanE"]["parameters"][2]]))
            t = rows[of]
            push!(wmeta["functions"], Dict{String,Any}(
                "mangled" => m, "demangled" => t["demangled"], "name" => name, "class" => "pv::Animal",
                "is_method" => true, "has_object_pointer" => true, "is_vararg" => false, "is_noexcept" => false,
                "return_type" => deepcopy(t["return_type"]), "return_type_source" => "dwarf",
                "parameters" => Any[Dict{String,Any}("name" => "this", "c_type" => "const pv::Animal*",
                                                     "julia_type" => "Ptr{Animal}"); deepcopy(params)],
                "parameters_source" => "dwarf", "virtual_dispatch" => Dict{String,Any}("of" => of)))
        end
        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "vrec"
        root = "$(escape_string(dir))"
        [link]
        enable_lto = false
        [wrap]
        language = "cpp"
        [types]
        strictness = "warn"
        allow_unknown_structs = true
        [cache]
        enabled = false
        """)
        cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
        res = redirect_stdout(devnull) do
            with_logger(NullLogger()) do
                _VR_W.generate_introspective_module_cpp(cfg, _VR_LIB, wmeta, "Vrec", _VR_W.create_type_registry(cfg), true)
            end
        end
        code = String(first(res))
        manifest = RepliBuild._read_json(joinpath(RepliBuild.ConfigurationManager.get_output_path(cfg), "thunk_manifest.json"))
        thunks = Set{String}(String.(manifest["function_thunks"]))
        body(name) = (m = match(Regex("^function $name\\(.*?\\n^end", "ms"), code); m === nothing ? "" : String(m.match))
        # Bound under the member's name, calling the function's thunk; the pure
        # member's own row, a refusal before, is not emitted.
        for (name, m) in (("pv_Animal_span", "_ZN18replibuild_virtual2v0EPKN2pv6AnimalE"),
                          ("pv_Animal_weigh", "_ZN18replibuild_virtual2v1EPKN2pv6AnimalENS0_4SpanE"))
            @test (name, occursin(m, body(name))) == (name, true)
            @test (name, occursin("ABI Safety Trap", body(name))) == (name, false)
            @test (m, m in thunks) == (m, true)
            @test (name, count(Regex("^function $name\\(", "m"), code)) == (name, 1)
        end
        @test !("_ZNK2pv6Animal4spanEv" in thunks) && !("_ZNK2pv6Animal5weighENS_4SpanE" in thunks)
        @test occursin("**Virtual.** Called through the vtable", code)
        # A scalar virtual keeps its own vtable call.
        @test "_ZNK2pv6Animal4nameEv" in thunks
        # The same metadata without the functions: the refusal, as before.
        res0 = redirect_stdout(devnull) do
            with_logger(NullLogger()) do
                _VR_W.generate_introspective_module_cpp(cfg, _VR_LIB, deepcopy(meta), "Vrec", _VR_W.create_type_registry(cfg), true)
            end
        end
        code0 = String(first(res0))
        m0 = match(r"^function pv_Animal_span\(.*?\n^end"ms, code0)
        @test m0 !== nothing && occursin("ABI Safety Trap", m0.match)
    end

    @testset "a virtual still called by symbol is named, never silent" begin
        # A virtual with a symbol whose signature no vtable call carries, and
        # no function of the forced unit: `Dog::span` defined and exported.
        wmeta = deepcopy(meta)
        t = rows["_ZNK2pv6Animal4spanEv"]
        dog_span = Dict{String,Any}("mangled" => "_ZNK2pv3Dog4spanEv", "demangled" => "pv::Dog::span() const",
                                    "name" => "span", "class" => "pv::Dog", "is_method" => true,
                                    "has_object_pointer" => true, "is_vararg" => false, "is_noexcept" => false,
                                    "return_type" => deepcopy(t["return_type"]), "return_type_source" => "dwarf",
                                    "parameters" => Any[Dict{String,Any}("name" => "this", "c_type" => "const pv::Dog*",
                                                                         "julia_type" => "Ptr{Dog}")],
                                    "parameters_source" => "dwarf")
        push!(wmeta["functions"], dog_span)
        @test any(r -> r["symbol"] == "_ZNK2pv3Dog4spanEv" && get(r, "virtual", false) == true,
                  wmeta["record_abi"]["Dog"]["methods"])
        dir = mktempdir()
        write(joinpath(dir, "replibuild.toml"), """
        [project]
        name = "vrec"
        root = "$(escape_string(dir))"
        [link]
        enable_lto = false
        [wrap]
        language = "cpp"
        [types]
        strictness = "warn"
        allow_unknown_structs = true
        [cache]
        enabled = false
        """)
        cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
        out = mktemp() do path, io
            res = redirect_stdout(io) do
                with_logger(NullLogger()) do
                    _VR_W.generate_introspective_module_cpp(cfg, _VR_LIB, wmeta, "Vrec", _VR_W.create_type_registry(cfg), true)
                end
            end
            close(io)
            (String(first(res)), read(path, String))
        end
        (code, report) = out
        m = match(r"wrap: (\d+) virtual member function\(s\) are called by symbol[^\n]*", report)
        @test m !== nothing
        m === nothing || @test occursin("pv::Dog::span() const", m.match)
        doc = match(r"\"\"\"\n    pv_Dog_span\(.*?\"\"\""s, code)
        @test doc !== nothing && occursin("**Virtual, called statically.**", doc.match)
        # A scalar virtual is not named.
        m === nothing || @test !occursin("legs", m.match)
    end
end
