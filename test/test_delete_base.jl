# =============================================================================
# Ending an object through its own destructor (library-free, 2026-12-31)
#
# C++'s `delete p` and `p->~X()` are virtual calls where X's destructor is
# virtual; the wrapper called X's destructor by its symbol. Here: which
# destructors the build makes a call for (Compiler._virtual_destructor_plan),
# the line of the forced unit each is, what a by-value temporary is still
# ended by, and what the wrapper does with and without the build's function.
#
# test_delete_base_live.jl builds test/delete_base_test and counts.
# =============================================================================

using Test
using RepliBuild
using Libdl
using Logging

const _DB_C = RepliBuild.Compiler
const _DB_W = RepliBuild.Wrapper
const _DB_G = RepliBuild.JLCSIRGenerator
const _DB_LIB = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))

_db_sym(cls, d) = "_ZN1k$(length(cls))$(cls)D$(d)Ev"
function _db_dtor(cls, d)
    r = only(_DB_C.parse_function_signatures([Dict{String,Any}("mangled" => _db_sym(cls, d), "demangled" => "k::$cls::~$cls()")]))
    r["parameters"] = Any[Dict{String,Any}("name" => "this", "julia_type" => "Ptr{$cls}", "c_type" => "$cls*")]
    r["return_type"] = Dict{String,Any}("c_type" => "void", "julia_type" => "Cvoid", "size" => 0)
    merge!(r, Dict{String,Any}("is_noexcept" => true, "is_vararg" => false, "has_object_pointer" => true,
                               "return_type_source" => "dwarf", "parameters_source" => "dwarf"))
    return r
end
function _db_rec(cls; base = nothing, header = "/k/k.h")
    d = Dict{String,Any}("kind" => "class", "byte_size" => "0x8", "scope" => "k", "decl_files" => [header],
                         "members" => Any[Dict{String,Any}("name" => "_vptr\$$cls", "julia_type" => "Ptr{Cvoid}",
                                                           "c_type" => "function_ptr(int)**", "offset" => "0x0", "size" => 8)])
    base === nothing || (d["base_classes"] = Any[Dict{String,Any}("type" => base, "offset" => 0, "virtual" => false)])
    return d
end
_db_decl(cls; virtual = true, access = "public") = Dict{String,Any}(
    "symbol" => _db_sym(cls, 4), "virtual" => virtual, "accessibility" => access, "artificial" => false, "deleted" => false)

# Abs: abstract. Node: not, with a subclass. Leaf: nothing derives from it.
# Prot, Priv: a destructor no caller may name. Src: declared in a source file.
# Flat: its destructor is not virtual. Late: virtual, with no D0 in the library.
function _db_metadata()
    structs = Dict{String,Any}("Abs" => _db_rec("Abs"), "Node" => _db_rec("Node"), "Leaf" => _db_rec("Leaf"; base = "Node"),
                               "Prot" => _db_rec("Prot"), "Priv" => _db_rec("Priv"), "Src" => _db_rec("Src"; header = "/k/k.cpp"),
                               "Flat" => _db_rec("Flat"), "Late" => _db_rec("Late"))
    abi = Dict{String,Any}(c => Dict{String,Any}("methods" => Any[_db_decl(c)]) for c in ("Abs", "Node", "Src", "Late"))
    abi["Prot"] = Dict{String,Any}("methods" => Any[_db_decl("Prot"; access = "protected")])
    abi["Priv"] = Dict{String,Any}("methods" => Any[_db_decl("Priv"; access = "private")])
    abi["Flat"] = Dict{String,Any}("methods" => Any[_db_decl("Flat"; virtual = false)])
    abi["Abs"]["pure_virtuals"] = ["k::Abs::size() const"]
    functions = Any[_db_dtor(c, d) for (c, ds) in ("Abs" => (0, 1, 2), "Node" => (0, 1, 2), "Leaf" => (0,), "Prot" => (0, 2),
                                                   "Priv" => (0, 2), "Src" => (0, 2), "Flat" => (2,), "Late" => (2,)) for d in ds]
    return Dict{String,Any}("functions" => functions, "struct_definitions" => structs, "record_abi" => abi,
                            "globals" => Dict{String,Any}(), "language" => "c++")
end
_db_plan(meta; kw...) = _DB_C._virtual_destructor_plan(meta["struct_definitions"], meta["record_abi"], meta["functions"],
                                                       get(kw, :exclude, String[]); first_id = get(kw, :first_id, 0))

# The metadata of the second extraction: a function per row, under the destructor's name.
function _db_built(meta; without = String[])
    m = deepcopy(meta)
    plan = _db_plan(meta)
    bound = Dict{String,Any}()
    for r in plan["candidates"]
        r["class"] in without && continue
        cls = r["class"]
        shim = "_ZN18replibuild_virtual$(ndigits(r["id"]) + 1)v$(r["id"])EPN1k$(length(cls))$(cls)E"
        f = _db_dtor(cls, 1)
        f["mangled"] = shim
        f["parameters"][1]["name"] = "self"
        delete!(f, "has_object_pointer")
        push!(m["functions"], f)
        bound[shim] = r
    end
    _DB_C._apply_default_argument_identity!(m["functions"], bound)
    m["default_arguments"] = Dict{String,Any}("candidates" => Any[], "bound" => collect(Any, values(bound)))
    m["default_arguments"]["destructors"] = _DB_C._unbound_destructors(plan, m["default_arguments"])
    return m
end

function _db_wrap(meta)
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "delbase"
    root = "$(escape_string(dir))"
    [wrap]
    language = "cpp"
    [cache]
    enabled = false
    """)
    cfg = RepliBuild.ConfigurationManager.load_config(joinpath(dir, "replibuild.toml"))
    return mktemp() do path, io
        res = redirect_stdout(io) do
            with_logger(NullLogger()) do
                _DB_W.generate_introspective_module_cpp(cfg, _DB_LIB, deepcopy(meta), "Delbase", _DB_W.create_type_registry(cfg), true)
            end
        end
        close(io)
        (String(first(res)), read(path, String))
    end
end
_db_function(code, name) = (m = match(Regex("^function $name\\(.*?^end", "ms"), code); m === nothing ? "" : String(m.match))
_db_doc(code, name) = (m = match(Regex("^    $name\\(this::Any\\).*?\"\"\"", "ms"), code); m === nothing ? "" : String(m.match))
_db_managed(code, cls) = (m = match(Regex("^mutable struct Managed$cls\$.*?^export Managed$cls", "ms"), code); m === nothing ? "" : String(m.match))

@testset "Ending an object through its own destructor" begin
    meta = _db_metadata()

    @testset "the plan: each virtual destructor in the library" begin
        plan = _db_plan(meta; first_id = 5)
        rows = plan["candidates"]
        @test [(r["class"], r["ends"], r["symbol"]) for r in rows] ==
              [("Abs", "delete", _db_sym("Abs", 0)), ("Abs", "destroy", _db_sym("Abs", 1)),
               ("Late", "destroy", _db_sym("Late", 2)), ("Leaf", "delete", _db_sym("Leaf", 0)),
               ("Node", "delete", _db_sym("Node", 0)), ("Node", "destroy", _db_sym("Node", 1)),
               ("Prot", "delete", _db_sym("Prot", 0)), ("Prot", "destroy", _db_sym("Prot", 2))]
        @test [r["id"] for r in rows] == collect(5:12)
        @test [r["class"] for r in rows if r["protected"]] == ["Prot", "Prot"]
        left = Dict(r["symbol"] => r["reason"] for r in plan["destructors"])
        @test sort!(collect(keys(left))) == sort([_db_sym("Priv", 0), _db_sym("Priv", 2), _db_sym("Src", 0), _db_sym("Src", 2)])
        @test left[_db_sym("Priv", 0)] == "its destructor is private"
        @test left[_db_sym("Src", 0)] == "no header of the library declares the class"
        @test !any(r -> r["class"] == "Abs", _db_plan(meta; exclude = ["k::Abs::*"])["candidates"])
        # In any order of the symbols, and the toolchain's classes in neither list.
        rev = merge(meta, Dict{String,Any}("functions" => reverse(meta["functions"])))
        @test _db_plan(rev; first_id = 5) == plan
        tc = deepcopy(meta)
        tc["struct_definitions"]["Abs"]["toolchain"] = true
        @test !any(r -> r["class"] == "Abs", vcat(_db_plan(tc)["candidates"], _db_plan(tc)["destructors"]))
    end

    @testset "the unit: one line each" begin
        rows = _db_plan(meta)["candidates"]
        text = [_DB_C._default_argument_line(r; probe = p) for r in rows, p in (false, true)]
        @test text[:, 1] == text[:, 2]
        @test text[1, 1] == "namespace replibuild_virtual { void v0(k::Abs* self) { delete self; } }   // $(_db_sym("Abs", 0)) through the vtable"
        @test text[2, 1] == "namespace replibuild_virtual { void v1(k::Abs* self) { self->~Abs(); } }   // $(_db_sym("Abs", 1)) through the vtable"
        prot = text[7, 1]
        @test occursin("struct replibuild_sub6 : k::Prot {}; void v6(k::Prot* self) { delete static_cast<replibuild_sub6*>(self); }", prot)
        @test occursin("static_cast<replibuild_sub7*>(self)->~replibuild_sub7();", text[8, 1])
        @test !any(l -> occursin('\n', l), text)
        unit = _DB_C._inline_ctor_unit_text(["/k/k.h"], Any[], Any[], rows)
        @test sort!(collect(values(_DB_C._unit_row_of_line(unit)))) == [(:default, k) for k in 1:8]
    end

    @testset "what became of each row" begin
        planned = _db_plan(meta)
        dplan = Dict{String,Any}("bound" => Any[r for r in planned["candidates"] if r["class"] == "Node"],
                                 "linked" => Any[r for r in planned["candidates"] if r["class"] == "Late"],
                                 "ends_why" => Dict(_db_sym("Leaf", 0) => "does not compile: x"))
        left = Dict(r["symbol"] => r["reason"] for r in _DB_C._unbound_destructors(planned, dplan))
        @test left[_db_sym("Leaf", 0)] == "does not compile: x"
        @test haskey(left, _db_sym("Abs", 0)) && haskey(left, _db_sym("Priv", 0))
        @test !haskey(left, _db_sym("Node", 0)) && !haskey(left, _db_sym("Late", 2))
    end

    built = _db_built(meta)
    shim(cls, form) = only(String(f["mangled"]) for f in built["functions"]
                           if get(get(f, "virtual_dispatch", Dict()), "ends", "") == form && f["class"] == "k::$cls")

    @testset "a temporary is still ended by the class's own destructor" begin
        raii = _DB_G._collect_class_raii(built)
        @test raii["Node"][:dtor] == _db_sym("Node", 1)
        @test raii["Node"][:symbols] == _DB_G._collect_class_raii(meta)["Node"][:symbols]
        @test [f["mangled"] for f in _DB_W._raii_rows(built, "Node")] == [f["mangled"] for f in _DB_W._raii_rows(meta, "Node")]
    end

    @testset "the wrapper with the build's functions" begin
        (code, report) = _db_wrap(built)
        for cls in ("Abs", "Node", "Leaf", "Prot")
            @test (cls, occursin(shim(cls, "delete"), _db_function(code, "k_$(cls)_delete_$(cls)"))) == (cls, true)
            @test (cls, count(Regex("ccall\\(\\(:$(shim(cls, "delete")), LIBRARY_PATH\\)"), _db_managed(code, cls))) == (cls, 2)
        end
        for cls in ("Abs", "Node", "Prot", "Late")
            @test (cls, occursin(shim(cls, "destroy"), _db_function(code, "k_$(cls)_destroy_$(cls)"))) == (cls, true)
        end
        @test occursin("**The deleting destructor.**", _db_doc(code, "k_Node_delete_Node"))
        @test occursin("Called through the vtable", _db_doc(code, "k_Node_delete_Node"))
        @test !occursin("own destructor: right for", _db_doc(code, "k_Node_delete_Node"))
        # As they were: a private destructor, a class in a source file, one that is not virtual.
        for cls in ("Priv", "Src")
            @test (cls, occursin(_db_sym(cls, 0), _db_managed(code, cls))) == (cls, true)
            @test (cls, occursin(_db_sym(cls, 0), _db_function(code, "k_$(cls)_delete_$(cls)"))) == (cls, true)
            @test occursin("own destructor: right for", _db_doc(code, "k_$(cls)_delete_$(cls)"))
        end
        @test occursin(_db_sym("Flat", 2), _db_function(code, "k_Flat_destroy_Flat")) && isempty(_db_managed(code, "Flat"))
        @test occursin("wrap: 8 destructor wrapper(s) call the object's own destructor", report)
        @test !occursin("others derive from", report) && !occursin("abstract class(es)", report)
        @test !occursin("virtual member function(s) whose call", report)
    end

    @testset "without one: an abstract class is refused, any other as before" begin
        (code, report) = _db_wrap(_db_built(meta; without = ["Abs", "Node"]))
        @test isempty(_db_managed(code, "Abs"))
        for f in ("k_Abs_delete_Abs", "k_Abs_destroy_Abs")
            body = _db_function(code, f)
            @test occursin("is an abstract class", body) && occursin("compiled no function", body)
            @test !occursin("ccall", body) && !occursin("invoke", body)
        end
        @test occursin(_db_sym("Node", 0), _db_managed(code, "Node"))
        @test occursin(r"others derive from are deleted by their own destructor[^\n]*Node \(the build compiled no function", report)
        # Metadata from before the build asked: the same, and a rebuild is the answer.
        (old, oldreport) = _db_wrap(meta)
        @test isempty(_db_managed(old, "Abs")) && occursin("rebuild it", _db_function(old, "k_Abs_delete_Abs"))
        @test occursin(_db_sym("Node", 0), _db_managed(old, "Node")) && occursin("Rebuild the package", oldreport)
        # ...except where such a build has another function that is `delete p`.
        withdel = deepcopy(meta)
        withdel["heap_constructors"] = Dict{String,Any}("deleters" => Dict{String,Any}("Node" => "_ZN16replibuild_force3delIN1k4NodeEEEvPT_"))
        (code2, _) = _db_wrap(withdel)
        @test occursin("_ZN16replibuild_force3delIN1k4NodeEEEvPT_", _db_managed(code2, "Node"))
        @test !occursin(_db_sym("Node", 0), _db_managed(code2, "Node"))
    end
end
