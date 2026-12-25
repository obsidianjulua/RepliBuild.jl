# test_exception_objects.jl — a C++ exception that crosses with its class and
# its object (2026-12-23), without a compiler or a library.
#
#   * the Julia exception: its fields, how it prints, what a released or
#     message-only one refuses;
#   * which classes the build asks the compiler about (ExceptionRows.jl): one
#     that derives from a class of `std`, one the linked IR throws, the bases of
#     those; the unit's text, the facts read back, what is refused and why;
#   * the wrapper's lines, one per class it defines.
#
# test_exception_objects_live.jl throws from a library.

using Test
using RepliBuild

const _EO_J = RepliBuild.JITManager
const _EO_X = RepliBuild.CxxExceptions
const _EO_U = RepliBuild.OwnershipUnit
const _EO_W = RepliBuild.Wrapper

struct _EOErr; code::Cint; end
struct _EOHidden; code::Cint; end
struct _EONone; code::Cint; end
_EO_X.class_row(::Type{_EOErr}) = _EO_X.ClassRow("ex::Err", "replibuild_own_excas_0", "/nowhere/libeo.so")
_EO_X.class_row(::Type{_EOHidden}) = _EO_X.NoClassRow("ex::Hidden", "no header declares it")

@testset "C++ exception objects" begin
    refusal(f) = try f(); "no error" catch e; e isa ArgumentError ? e.msg : "threw $(repr(e))" end

    @testset "the Julia exception" begin
        m = _EO_J.CxxException("vector::at")
        @test (m.message, m.type, m.object) == ("vector::at", "", nothing)
        @test m == _EO_J.CxxException("vector::at")
        @test sprint(showerror, m) == "C++ exception: vector::at"
        @test repr(m) == "RepliBuild.JITManager.CxxException(\"vector::at\")" || repr(m) == "CxxException(\"vector::at\")"
        @test !RepliBuild.isalive(m)
        @test RepliBuild.release!(m) === nothing

        # A null handle is what a released exception holds.
        e = _EO_J.CxxException("Syntax error", "ex::Err", _EO_J.CaughtException(C_NULL))
        @test sprint(showerror, e) == "C++ exception: ex::Err: Syntax error"
        @test !RepliBuild.isalive(e)
        @test RepliBuild.release!(e) === nothing
        @test occursin("was released", refusal(() -> RepliBuild.exception_object(e, _EOErr)))

        @test occursin("only its message crossed", refusal(() -> RepliBuild.exception_object(m, _EOErr)))
        @test occursin("`ex::Hidden`: no header declares it", refusal(() -> RepliBuild.exception_object(e, _EOHidden)))
        none = refusal(() -> RepliBuild.exception_object(e, _EONone))
        @test occursin("no exception class", none) && occursin("RepliBuild.build", none)

        # An object whose exception was released passes nowhere.
        x = _EO_X.ExceptionObject{_EOErr}(Ptr{_EOErr}(16), e.object, "ex::Err")
        for f in (() -> _EO_J.pointer_arg(Ptr{_EOErr}, x), () -> _EO_J.pointer_arg(Ptr{Cvoid}, x),
                  () -> _EO_J.pointer_arg(_EO_J.ClassRef{_EOErr}, x), () -> Base.unsafe_convert(Ptr{_EOErr}, x),
                  () -> x[], () -> x.code, () -> RepliBuild.member(x, :code))
            @test occursin("was released", refusal(f))
        end
        @test_throws MethodError _EO_J.pointer_arg(Cstring, x)
        @test occursin("(released)", sprint(show, x))
        # Nothing new is ambiguous.
        @test isempty(detect_ambiguities(_EO_X, _EO_J, RepliBuild.CxxObjects))
    end

    @testset "a Julia error is still found by its number" begin
        id = _EO_J.keep_julia_error(DomainError(3, "mine"))
        @test_throws DomainError(3, "mine") _EO_J.throw_cxx("RepliBuild: Julia error #$id, thrown by a Julia function C++ called")
        @test_throws _EO_J.CxxException("plain") _EO_J.throw_cxx("plain")
    end

    base(t, scope) = Dict{String,Any}("type" => t, "scope" => scope, "offset" => 0)
    rec(scope, bases...; files = ["/src/ex.hpp"], extra...) =
        merge(Dict{String,Any}("kind" => "class", "byte_size" => "0x10", "scope" => scope, "decl_files" => files,
                               "members" => Any[], "base_classes" => Any[bases...]),
              Dict{String,Any}(String(k) => v for (k, v) in extra))
    structs = Dict{String,Any}(
        "Err" => rec("ex", base("exception", "std")),
        "Syntax" => rec("ex", base("Err", "ex")),
        # Named like its base: another class, and no base of itself.
        "exception" => rec("ex", base("exception", "std")),
        "Shared" => rec("ex", base("enable_shared_from_this<ex::Shared>", "std")),
        "Reason" => rec("ex"), "Refusal" => rec("ex", base("Reason", "ex")),
        "Plain" => rec("ex"),
        "Hidden" => rec("ex", base("logic_error", "std"); files = ["/src/ex.cpp"]),
        "Two" => rec("ex", base("exception", "std"); conflict = true),
        "Tmpl<int, 3>" => rec("ex", base("runtime_error", "std")),
        "bad_thing" => rec("std", base("exception", "std"); toolchain = true),
        "__enum__Kind" => Dict{String,Any}("kind" => "enum"))
    ir = """
      call void @__cxa_throw(ptr %3, ptr @_ZTIN2ex7RefusalE, ptr null) #9
      invoke void @__cxa_throw(ptr nonnull %3, ptr nonnull @_ZTIi, ptr null)
      call void @__cxa_throw(ptr %exn, ptr @"_ZTISt13runtime_error", ptr @_ZNSt13runtime_errorD1Ev)
    declare void @__cxa_throw(ptr, ptr, ptr)
      %4 = call ptr @_ZTIN2ex5PlainE()
    """

    @testset "what the library throws" begin
        mktempdir() do d
            f = joinpath(d, "a.ll")
            write(f, ir)
            @test _EO_U.thrown_classes([f, joinpath(d, "gone.ll")]) == Set(["ex::Refusal", "int", "std::runtime_error"])
        end
    end

    plan = Dict{String,Any}("candidates" => Any[Dict{String,Any}("id" => 0, "key" => "Err", "expr" => "ex::Err",
                                                                 "headers" => ["/src/ex.hpp"], "from" => "f returns it",
                                                                 "c_type" => "Err", "ret" => true)],
                            "skipped" => Any[])
    _EO_U.add_exceptions!(plan, keys(structs), structs, Dict{String,Any}(); thrown = Set(["ex::Refusal", "int"]))
    rows = plan["candidates"]

    @testset "which classes are asked about" begin
        exc = rows[2:end]
        @test [r["class"] for r in exc] == ["Err", "Reason", "Refusal", "Shared", "Syntax", "Tmpl<int, 3>", "exception"]
        @test [r["id"] for r in rows] == 0:length(rows)-1
        @test all(r -> _EO_U.row_kind(r) === :exception && _EO_U.row_helpers(r) == ("excas",), exc)
        @test [r["class"] for r in exc if r["thrown"]] == ["Reason", "Refusal"]
        @test exc[1]["expr"] == "ex::Err" && exc[1]["headers"] == ["/src/ex.hpp"] && exc[1]["bytes"] == 16
        # Apart from the row a class has for being returned by value.
        @test exc[1]["key"] != rows[1]["key"]
        @test Dict(s["key"] => s["reason"] for s in plan["skipped"]) ==
              Dict("exception:Hidden" => "no header declares it",
                   "exception:Two" => "no line of C++ can name it (a type local to a file or a function, or a name two scopes share)")
    end

    @testset "the unit's text" begin
        text = _EO_U.unit_text(["/src/ex.hpp"], rows)
        lines = split(text, '\n')
        at = _EO_U.row_of_line(text)
        @test sort!(collect(values(at))) == [r["id"] for r in rows]
        @test startswith(lines[only(k for (k, v) in at if v == 1)], "RB_OWN_EXC_ROW(1, ex::Err)")
        @test occursin("std::rethrow_exception", text)
        # A unit with no exception row is what it was.
        @test !occursin("exc_as", _EO_U.unit_text(["/src/ex.hpp"], rows[1:1]))
    end

    @testset "what the compiler answered" begin
        id(c) = Int(only(r for r in rows if get(r, "class", "") == c)["id"])
        std = _EO_U.EXC_CATCHES + _EO_U.EXC_STD
        answers = Dict("Err" => (16, std), "Reason" => (16, 1), "Refusal" => (16, 1), "Shared" => (16, 1),
                       "Syntax" => (24, std), "Tmpl<int, 3>" => (16, 0), "exception" => (16, std))
        mktempdir() do d
            f = joinpath(d, "own.ll")
            write(f, join(("""
                define weak_odr void @_ZN16replibuild_force9own_factsILy$(id(c))ELy$(size)ELy8ELy7EEEvv() {
                define weak_odr void @_ZN16replibuild_force9exc_factsILy$(id(c))ELy$(flags)EEEvv() {
                define ptr @replibuild_own_excas_$(id(c))(ptr %p) {
                """ for (c, (size, flags)) in answers), ""))
            @test _EO_U.exc_facts(f) == Dict(id(c) => flags for (c, (_, flags)) in answers)
            p = Dict{String,Any}("rows" => Any[r for r in rows if haskey(r, "class")], "skipped" => copy(plan["skipped"]))
            _EO_U.checked!(p, f)
            own = _EO_U.metadata(p, structs, Dict{String,Any}())
            @test own["exceptions"] == Dict(
                "Err" => Dict("name" => "ex::Err", "symbol" => "replibuild_own_excas_$(id("Err"))", "std" => true),
                "Reason" => Dict("name" => "ex::Reason", "symbol" => "replibuild_own_excas_$(id("Reason"))", "std" => false),
                "Refusal" => Dict("name" => "ex::Refusal", "symbol" => "replibuild_own_excas_$(id("Refusal"))", "std" => false),
                "exception" => Dict("name" => "ex::exception", "symbol" => "replibuild_own_excas_$(id("exception"))", "std" => true))
            no = own["not_exceptions"]
            # `Shared` is no exception class at all, and nothing is said of it.
            @test sort!(collect(keys(no))) == ["Hidden", "Syntax", "Tmpl<int, 3>", "Two"]
            @test no["Hidden"] == Dict("name" => "ex::Hidden", "reason" => "no header declares it")
            @test occursin("24 bytes where the library's is 16", no["Syntax"]["reason"])
            @test no["Tmpl<int, 3>"]["reason"] == _EO_U.EXC_CANNOT_CATCH
            # Neither is a type that crosses by value.
            @test isempty(own["types"]) && isempty(own["skipped"])
        end
        # A library that did not build with the unit has none, with the reason.
        p = Dict{String,Any}("rows" => Any[r for r in rows if haskey(r, "class")], "skipped" => Any[])
        own = _EO_U.metadata(_EO_U.refused!(p, "ld: no"), structs, Dict{String,Any}())
        @test !haskey(own, "exceptions") && occursin("ld: no", own["not_exceptions"]["Err"]["reason"])
    end

    meta = Dict{String,Any}("struct_definitions" => Dict{String,Any}(), "ownership" => Dict{String,Any}(
        "types" => Dict{String,Any}(), "skipped" => Any[],
        "exceptions" => Dict{String,Any}("Err" => Dict{String,Any}("name" => "ex::Err", "symbol" => "replibuild_own_excas_1"),
                                         "Bool" => Dict{String,Any}("name" => "ex::Bool", "symbol" => "replibuild_own_excas_0"),
                                         "Gone" => Dict{String,Any}("name" => "ex::Gone", "symbol" => "replibuild_own_excas_2")),
        "not_exceptions" => Dict{String,Any}("Hidden" => Dict{String,Any}("name" => "ex::Hidden", "reason" => "no \"header\" \$x"))))

    @testset "the wrapper's lines" begin
        chunk(m, emitted) = redirect_stdout(() -> _EO_W._exception_class_chunk(m, emitted, _EO_W._sanitize_cpp_type_name), devnull)
        text = chunk(meta, Set(["Err", "Hidden", "Other"]))
        @test [l for l in split(text, '\n') if startswith(l, "RepliBuild")] == [
            "RepliBuild.CxxExceptions.class_row(::Core.Type{Err}) = " *
                "RepliBuild.CxxExceptions.ClassRow(\"ex::Err\", \"replibuild_own_excas_1\", LIBRARY_PATH)",
            "RepliBuild.CxxExceptions.class_row(::Core.Type{Hidden}) = " *
                "RepliBuild.CxxExceptions.NoClassRow(\"ex::Hidden\", \"no \\\"header\\\" \\\$x\")"]
        @test chunk(meta, Set(["Other"])) == ""
        @test chunk(Dict{String,Any}(), Set(["Err"])) == ""
        # A record the name screen moves takes its row with it.
        _EO_W._rename_record!(meta, "Bool", "c_Bool")
        @test occursin("Core.Type{c_Bool}) = RepliBuild.CxxExceptions.ClassRow(\"ex::Bool\"", chunk(meta, Set(["c_Bool"])))
    end

    @testset "one place records a caught exception" begin
        capi = read(joinpath(pkgdir(RepliBuild), "src", "mlir", "impl", "JLCSCAPIWrappers.cpp"), String)
        # The guards (what catches on Windows) and `jlcs_jit_invoke` record
        # what a landing pad does.
        @test occursin("static void jlcs_guard_catch() { jlcs_catch_current_exception(); }", capi)
        @test count("std::current_exception()", capi) == 1
        native = read(joinpath(pkgdir(RepliBuild), "src", "IRGen", "MLIRNative.jl"), String)
        for f in ("jlcs_take_pending_exception", "jlcs_exception_type", "jlcs_exception_ptr", "jlcs_release_exception")
            @test occursin(f * "(", capi) && occursin(":" * f * ",", native)
        end
    end
end
