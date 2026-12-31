# test/test_implicit_ctor.jl: the forced unit's row for a class whose source
# declares no constructor (`Compiler._implicit_constructor_rows`, the heap plan
# it is part of), and the check on an object a virtual call is made on
# (`JITManager.virtual_object`, `Wrapper._virtual_object_text`).
# Toolchain-free. test_implicit_ctor_live.jl builds, wraps and calls them.

using Test
using RepliBuild

const IC = RepliBuild.Compiler
const ICJ = RepliBuild.JITManager

@testset "A class whose source declares no constructor" begin
    hdr = ["/src/lib/include/lib.h"]
    def(; kw...) = merge(Dict{String,Any}("kind" => "class", "decl_files" => hdr, "scope" => "ic"),
                         Dict{String,Any}(String(k) => v for (k, v) in kw))
    ctor(sym; artificial = false, deleted = false, acc = "public") =
        Dict{String,Any}("symbol" => sym, "accessibility" => acc, "artificial" => artificial, "deleted" => deleted)
    ctors(cs...) = Dict{String,Any}("constructors" => Any[cs...])
    sd = Dict{String,Any}(
        "Lock" => def(), "Box<int>" => def(), "ic::Split" => def(scope = ""), "Copied" => def(),
        "NoFacts" => def(),
        "Made" => def(), "Declared" => def(), "Deleted" => def(), "Hidden" => def(),
        "Tool" => def(toolchain = true), "Twice" => def(conflict = true), "string" => def(scope = "std::__cxx11"),
        "Local" => def(scope = "f()"), "Unscoped" => delete!(def(), "scope"),
        "Source" => def(decl_files = ["/src/lib/lib.cpp"]), "__enum__Mode" => Dict{String,Any}("kind" => "enum"))
    ra = Dict{String,Any}(
        "Lock" => Dict{String,Any}("methods" => Any[]),
        # Only the implicit copy is in the debug info: the default one is implicit too.
        "Copied" => ctors(ctor("_ZN2ic6CopiedC4ERKS0_"; artificial = true)),
        # The implicit default one is there already: its own row, not another.
        "Made" => ctors(ctor("_ZN2ic4MadeC4Ev"; artificial = true)),
        # A declared constructor, whatever it is, takes the implicit one away.
        "Declared" => ctors(ctor("_ZN2ic8DeclaredC4Ei")),
        "Deleted" => ctors(ctor("_ZN2ic7DeletedC4Ev"; deleted = true)),
        "Hidden" => ctors(ctor("_ZN2ic6HiddenC4Ev"; acc = "private")))
    for k in keys(sd)
        k in ("NoFacts", "__enum__Mode") || haskey(ra, k) || (ra[k] = Dict{String,Any}())
    end

    rows = IC._implicit_constructor_rows(sd, ra, String[])
    @testset "which classes the compiler is asked about" begin
        @test [r["type"] for r in rows] == ["ic::Box<int>", "ic::Copied", "ic::Lock", "ic::NoFacts", "ic::Split"]
        for r in rows
            @test r["implicit"] === true && isempty(r["parameters"]) && r["omitted"] == 0 && r["headers"] == hdr
        end
        # `[wrap] exclude_symbols` drops one as it drops a constructor.
        left(p) = [r["class"] for r in IC._implicit_constructor_rows(sd, ra, [p])]
        @test left("ic::Lock::*") == ["Box<int>", "Copied", "NoFacts", "ic::Split"]
        @test left("ic::Box<int>::Box()") == ["Copied", "Lock", "NoFacts", "ic::Split"]
        @test left("ic::Lock::unlock*") == [r["class"] for r in rows]
    end

    @testset "only a class a caller could use an object of" begin
        meth(sym; acc = "public", artificial = false) =
            Dict{String,Any}("symbol" => sym, "accessibility" => acc, "artificial" => artificial, "deleted" => false)
        ms(xs...) = Dict{String,Any}("methods" => Any[xs...])
        one = Any[Dict{String,Any}("name" => "n", "c_type" => "int")]
        d = Dict{String,Any}(
            "Lock" => def(members = one), "Taken" => def(members = one), "Box<int>" => def(members = one),
            "Child" => def(members = [], base_classes = Any[Dict{String,Any}("type" => "Lock")]),
            "Guard" => def(members = []), "Inner" => def(members = one), "Closed" => def(members = one),
            "Trait" => def(members = []))
        a = Dict{String,Any}("Lock" => ms(meth("_ZN2ic4Lock8try_lockEv")),
                             "Guard" => ms(meth("_ZN2ic5GuardD4Ev"), meth("_ZN2ic5Guard1fEv")),
                             "Closed" => ms(meth("_ZN2ic6Closed1fEv"; acc = "private"), meth("_ZN2ic6ClosedaSERKS0_"; artificial = true)),
                             "Trait" => ms(meth("_ZN2ic5Trait3runEv")))
        fns = Any[Dict{String,Any}("parameters" => Any[Dict{String,Any}("name" => "this", "c_type" => "ic::Inner*"),
                                                       Dict{String,Any}("name" => "t", "c_type" => "const Taken&"),
                                                       Dict{String,Any}("name" => "v", "c_type" => "std::vector<Box<int>*>&")])]
        asked = [r["class"] for r in IC._implicit_constructor_rows(d, a, String[]; functions = fns)]
        # Not `Inner` (no function takes it), `Closed` (nothing public), nor
        # `Trait` (nothing to construct).
        @test asked == ["Box<int>", "Child", "Guard", "Lock", "Taken"]
        @test length(IC._implicit_constructor_rows(d, a, String[])) == length(d)
    end

    @testset "in the heap plan, after the constructors' own rows" begin
        plan = IC._heap_constructor_plan(sd, ra, Any[], String[]; demangle = s -> Dict(
            "_ZN2ic4MadeC4Ev" => "ic::Made::Made()", "_ZN2ic8DeclaredC4Ei" => "ic::Declared::Declared(int)",
            "_ZN2ic7DeletedC4Ev" => "ic::Deleted::Deleted()", "_ZN2ic6HiddenC4Ev" => "ic::Hidden::Hidden()",
            "_ZN2ic6CopiedC4ERKS0_" => "ic::Copied::Copied(ic::Copied const&)")[s])["candidates"]
        @test [r["id"] for r in plan] == collect(0:length(plan)-1)
        @test count(r -> r["class"] == "Made", plan) == 1
        k = findfirst(r -> get(r, "implicit", false) == true, plan)
        @test all(r -> get(r, "implicit", false) == true, plan[k:end])
        @test [r["class"] for r in plan[k:end]] == [r["class"] for r in rows]
        lock = only(r for r in plan if r["class"] == "Lock")
        line = IC._heap_line(lock)
        @test occursin("n$(lock["id"])() { return new ic::Lock(); }", line) && !occursin('\n', line)
        # A line of the unit is traced back to it as to any heap row.
        text = IC._inline_ctor_unit_text(hdr, Any[], Any[], Any[], plan)
        @test count(v -> v[1] === :heap, values(IC._unit_row_of_line(text))) == length(plan)
    end
end

struct ICObject        # as a C++ object with a vtable: its pointer is the first word
    vptr::Ptr{Cvoid}
    n::Cint
end

@testset "A virtual call needs an object a constructor has run on" begin
    arg(x) = ICJ.pointer_arg(Ptr{ICObject}, x)
    refusal(f) = try f() catch e; e end
    live = Ref(ICObject(Ptr{Cvoid}(16), 3))
    zeroed = Ref(ICObject(C_NULL, 0))
    a = ICJ.virtual_object(arg(live), "ic::Clip::execute()", "ManagedClip")
    @test a === arg(live)
    e = refusal(() -> ICJ.virtual_object(arg(zeroed), "ic::Clip::execute()", "ManagedClip"))
    @test e isa ArgumentError
    @test occursin("`ic::Clip::execute()`", e.msg) && occursin("ManagedClip(args...)", e.msg) && occursin("vtable", e.msg)
    e = refusal(() -> ICJ.virtual_object(arg(zeroed), "ic::Clip::execute()", ""))
    @test e isa ArgumentError && !occursin("Managed", e.msg)
    null = Ptr{ICObject}(C_NULL)
    @test refusal(() -> ICJ.virtual_object(arg(null), "f", "")) isa ArgumentError
    @test ICJ.virtual_object(arg(null), "f", ""; null = true).ptr == C_NULL      # delete of null
    @test refusal(() -> ICJ.virtual_object(arg(zeroed), "f", ""; null = true)) isa ArgumentError

    text(arg, f; made = Set{String}()) = RepliBuild.Wrapper._virtual_object_text(arg, f, "ic::Clip::execute() const", made)
    f = Dict{String,Any}("class" => "ic::Clip")
    p = "RepliBuild.JITManager.pointer_arg(Ptr{Clip}, this)"
    @test text(p, f; made = Set(["Clip"])) ==
          "RepliBuild.JITManager.virtual_object($p, \"ic::Clip::execute() const\", \"ManagedClip\")"
    @test text(p, f) == "RepliBuild.JITManager.virtual_object($p, \"ic::Clip::execute() const\", \"\")"
    ends(how) = merge(f, Dict{String,Any}("virtual_dispatch" => Dict{String,Any}("of" => "x", "ends" => how)))
    @test endswith(text(p, ends("delete")), "; null = true)")
    @test !occursin("null = true", text(p, ends("destroy")))
    @test text("_rb_s1.ptr", f) == "_rb_s1.ptr"
end
