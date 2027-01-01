# =============================================================================
# The instances of a variable template (2026-12-31)
#
# clang names every instance of a variable template (`slot<A>`, `slot<B>`), and
# of a static data member template, by the template's bare name; the arguments
# are in the symbol. GeneratorCpp named an accessor from the DWARF name alone,
# so every instance was `ty_slot()`, one method was left, and it read an
# arbitrary one of them. Each is now named from its symbol
# (`_global_accessor_name`), and two that still share a name are bound by
# neither (`_unbound_template_instances`).
#
# Library-free: the symbols are clang 23's. test_variable_templates_live.jl
# builds, wraps and calls a library of this shape.
# =============================================================================

using Test
using RepliBuild
using Libdl

const _VT_C = RepliBuild.Compiler
const _VT_W = RepliBuild.Wrapper
const _VT_LIBREF = abspath(first(filter(p -> occursin("libjulia", basename(p)), Libdl.dllist())))

_vt_global(name, scope, symbol; julia_type = "Cint", more...) =
    symbol => Dict{String,Any}("name" => name, "scope" => scope, "symbol" => symbol, "c_type" => "int",
                               "julia_type" => julia_type, (String(k) => v for (k, v) in more)...)

# The module GeneratorCpp (or GeneratorC) writes for `globals`, and what it printed.
function _vt_generate(globals; lang = :cpp)
    md = Dict{String,Any}("functions" => Any[], "struct_definitions" => Dict{String,Any}(), "globals" => globals)
    mktempdir() do dir
        toml = joinpath(dir, "replibuild.toml")
        write(toml, """
        [project]
        name = "vtsynth"
        root = "$(escape_string(dir))"

        [wrap]
        language = "$lang"
        """)
        cfg = RepliBuild.ConfigurationManager.load_config(toml)
        gen = lang === :cpp ? _VT_W.generate_introspective_module_cpp : _VT_W.generate_introspective_module_c
        path = joinpath(dir, "out.txt")
        out = open(path, "w") do io
            redirect_stdout(io) do
                gen(cfg, _VT_LIBREF, md, "VtSynth", _VT_W.create_type_registry(cfg), false)
            end
        end
        return (out isa Tuple ? String(first(out)) : String(out), read(path, String))
    end
end

_vt_binds(code, name, sym) =
    occursin(Regex("^function $(name)\\(\\)::\\w+\n +ptr = cglobal\\(\\(:$(sym), ", "m"), code) &&
    occursin(Regex("^function $(name)_ptr\\(\\)::Ptr\\{\\w+\\}\n +return cglobal\\(\\(:$(sym), ", "m"), code)

@testset "the symbol says which instance a variable is" begin
    args(s, n) = _VT_C._variable_template_args(s, n)
    @test args("_ZN2ty4slotINS_1AEEE", "slot") == "<ty::A>"
    @test args("_ZN2ty8numberedILin3EEE", "numbered") == "<-3>"
    @test args("_ZN2ty5Plain4heldINS_1BEEE", "held") == "<ty::B>"
    # The class's arguments are its scope's, not the variable's.
    @test args("_ZN2ty3RegINS_1AEE4hitsE", "hits") === nothing
    @test args("_ZN2ty3RegINS_1AEE4seenINS_1BEEE", "seen") == "<ty::B>"
    # An ABI tag stands between the name and its arguments.
    @test args("_ZN2ty4textB5cxx11INS_1AEEE", "text") == "<ty::A>"
    @test args("_ZN2ty5plainE", "plain") === nothing
    @test args("plain", "plain") === nothing
    @test args("_ZN2ty4slot", "slot") === nothing          # read by no demangler
end

@testset "a name from the arguments, spelled as a type's instance is" begin
    name = _VT_W._global_accessor_name
    @test name("ty", "slot", "_ZN2ty4slotINS_1AEEE") == "ty_slot_ty_A"
    # The class template's instance of the same arguments.
    for (sym, args) in (("_ZN2ty4slotINS_1AEEE", "<ty::A>"), ("_ZN2ty4slotISt4pairIiiEEE", "<std::pair<int, int> >"),
                        ("_ZN2ty4slotIPNS_1AEEE", "<ty::A *>"))
        @test name("ty", "slot", sym) == "ty_" * _VT_W._sanitize_cpp_type_name("slot" * args)
    end
    @test name("ty", "slot", "_ZN2ty4slotISt4pairIiiEEE") == "ty_slot_std_pair_int_int"
    @test name("ty", "numbered", "_ZN2ty8numberedILi1EEE") == "ty_numbered_1"
    @test name("ty", "numbered", "_ZN2ty8numberedILin3EEE") == "ty_numbered_minus_3"
    @test name("ty::Reg<ty::A>", "seen", "_ZN2ty3RegINS_1AEE4seenINS_1BEEE") == "ty_Reg_ty_A_seen_ty_B"
    @test name("", "top", "_Z3topIiE") == "top_int"
    # No instance: the name it always had.
    for (scope, bare, sym) in (("cfg", "depth", "_ZN3cfg5depthE"), ("", "g_top", "g_top"), ("", "end", "end"),
                               ("ty::Reg<ty::A>", "hits", "_ZN2ty3RegINS_1AEE4hitsE"), ("", "a__b_", "a__b_"))
        q = isempty(scope) ? bare : replace(scope * "::" * bare, "::" => "_")
        @test name(scope, bare, sym) == _VT_W.make_cpp_identifier(q)
    end
end

@testset "each instance has accessors of its own" begin
    gl = Dict(_vt_global("slot", "ty", "_ZN2ty4slotINS_1AEEE"), _vt_global("slot", "ty", "_ZN2ty4slotINS_1BEEE"),
              _vt_global("slot", "ty", "_ZN2ty4slotINS_1CEEE"), _vt_global("numbered", "ty", "_ZN2ty8numberedILi1EEE"),
              _vt_global("held", "ty::Plain", "_ZN2ty5Plain4heldINS_1BEEE"; record_member = true),
              _vt_global("plain", "ty", "_ZN2ty5plainE"),
              _vt_global("text", "ty", "_ZN2ty4textB5cxx11INS_1AEEE"; julia_type = "Any"),
              _vt_global("tslot", "ty", "_ZN2ty5tslotINS_1AEEE"; thread_local = true, tls_refused = "why"),
              _vt_global("tslot", "ty", "_ZN2ty5tslotINS_1BEEE"; thread_local = true, tls_refused = "why"))
    (code, said) = _vt_generate(gl)
    for (n, s) in (("ty_slot_ty_A", "_ZN2ty4slotINS_1AEEE"), ("ty_slot_ty_B", "_ZN2ty4slotINS_1BEEE"),
                   ("ty_slot_ty_C", "_ZN2ty4slotINS_1CEEE"), ("ty_numbered_1", "_ZN2ty8numberedILi1EEE"),
                   ("ty_Plain_held_ty_B", "_ZN2ty5Plain4heldINS_1BEEE"), ("ty_plain", "_ZN2ty5plainE"))
        @test _vt_binds(code, n, s)
    end
    @test occursin("Get value of global variable `ty::slot<ty::A>`.", code)
    @test occursin("Get value of global variable `ty::plain`.", code)
    # The shared name is bound to none of them, under any kind of accessor.
    @test !occursin(r"function ty_(slot|numbered|text|tslot|Plain_held)(_ptr)?\(", code)
    @test occursin("function ty_text_ty_A_ptr()", code) && !occursin("function ty_text_ty_A()", code)
    @test occursin("`ty::tslot<ty::A>` is a thread-local global", code)
    @test all(n -> occursin("function $n()", code), ("ty_tslot_ty_A", "ty_tslot_ty_A_ptr", "ty_tslot_ty_B", "ty_tslot_ty_B_ptr"))
    @test !occursin("get no accessor", said)
    m = Module(:VtSynthProbe)
    Base.include_string(m, code)
    mod = Base.invokelatest(getfield, m, :VtSynth)
    exported = Base.invokelatest(names, mod)
    @test all(in(exported), (:ty_slot_ty_A, :ty_slot_ty_A_ptr, :ty_slot_ty_B, :ty_slot_ty_C)) && !(:ty_slot in exported)
end

@testset "two of one name are bound by neither, and the wrap names both" begin
    gl = Dict(_vt_global("clash", "vt", "_ZN2vt5clashINS_2in1TEEE"), _vt_global("clash", "vt", "_ZN2vt5clashINS_4in_TEEE"),
              _vt_global("mark", "vt", "_ZN2vt4markINS_1AEEE"), _vt_global("mark", "vt", "_ZN2vt4markINS_1BEEE"),
              _vt_global("mark_vt_A", "vt", "_ZN2vt9mark_vt_AE"),
              # `slot<A>`'s address accessor is `slot<A_ptr>`'s value accessor.
              _vt_global("slot", "vt", "_ZN2vt4slotINS_1AEEE"), _vt_global("slot", "vt", "_ZN2vt4slotINS_5A_ptrEEE"),
              # Two only their symbols could tell apart, and no demangler reads those.
              _vt_global("odd", "vt", "_ZN2vt3oddXXa"), _vt_global("odd", "vt", "_ZN2vt3oddXXb"))
    (code, said) = _vt_generate(gl)
    @test !occursin("vt_clash", code) && !occursin("vt_slot", code) && !occursin("vt_odd", code)
    # A global that is no instance keeps its name; the instance is left out.
    @test _vt_binds(code, "vt_mark_vt_A", "_ZN2vt9mark_vt_AE") && _vt_binds(code, "vt_mark_vt_B", "_ZN2vt4markINS_1BEEE")
    @test !occursin(":_ZN2vt4markINS_1AEEE", code)
    @test occursin("wrap: 7 instance(s) of C++ variable templates get no accessor", said)
    @test occursin("vt::clash<vt::in::T> (_ZN2vt5clashINS_2in1TEEE) shares it with vt::clash<vt::in_T> (_ZN2vt5clashINS_4in_TEEE)", said)
    @test occursin("vt::mark<vt::A> (_ZN2vt4markINS_1AEEE) shares it with vt::mark_vt_A (_ZN2vt9mark_vt_AE)", said)
    # Left out of the library's surface, one gives the other the name.
    delete!(gl, "_ZN2vt5clashINS_4in_TEEE")
    @test _vt_binds(first(_vt_generate(gl)), "vt_clash_vt_in_T", "_ZN2vt5clashINS_2in1TEEE")
end

@testset "a thread-local instance is refused by the plan, not by the link" begin
    gl = Dict(_vt_global("tslot", "ty", "_ZN2ty5tslotINS_1AEEE"; thread_local = true),
              _vt_global("tplain", "ty", "_ZN2ty6tplainE"; thread_local = true))
    rows = Dict(r["symbol"] => r for r in _VT_C._tls_accessor_plan(gl, :cpp))
    @test occursin("an instance of a variable template", get(rows["_ZN2ty5tslotINS_1AEEE"], "reason", ""))
    @test haskey(rows["_ZN2ty6tplainE"], "accessor")
end

@testset "a C wrapper names a global by its symbol, whatever it looks like" begin
    gl = Dict(_vt_global("g_top", "", "g_top"), _vt_global("_ZN2ty4slotINS_1AEEE", "", "_ZN2ty4slotINS_1AEEE"))
    (code, _) = _vt_generate(gl; lang = :c)
    @test _vt_binds(code, "g_top", "g_top") && _vt_binds(code, "_ZN2ty4slotINS_1AEEE", "_ZN2ty4slotINS_1AEEE")
end
