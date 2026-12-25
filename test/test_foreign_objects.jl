# =============================================================================
# An object of one class where C++ takes another (2026-12-24)
#
# A pointer, a reference and the object of a method are `::Any` in a C++
# wrapper, and an owning object converts to `Ptr{Cvoid}`: an object of any
# class passed at any of them, and C++ read its bytes as the class it expected.
# `CxxClasses` answers from what the wrapper says of its classes; this holds
# the rule on stand-in classes, the text the generator writes for it, and the
# method a string object gets beside a `const std::string&` overload. No
# toolchain. The live half is `test_foreign_objects_live.jl`.
#
# Negative checks (each made, seen to fail, restored): `relation` answering
# `:unknown`; `same_name` answering `true`; `_object_at` answering 0;
# `_string_object_twins!` returning at once.
# =============================================================================

using InteractiveUtils: code_llvm
using Test
using RepliBuild

const _FO_C = RepliBuild.CxxClasses
const _FO_J = RepliBuild.JITManager
const _FO_O = RepliBuild.CxxObjects
const _FO_W = RepliBuild.Wrapper

# A wrapper's module, as the generator writes one.
module _FOLib
import RepliBuild
struct Base1; a::Int64; end
struct Second; b::Int64; end
struct Leaf; a::Int64; end
struct Multi; a::Int64; b::Int64; end
struct Virt; v::Int64; end
struct Other; x::Int64; y::Int64; end
struct Failure; w::Int64; end
struct Strange; w::Int64; end
struct Decl end
struct shared_ptr_Box end
struct Unlisted; x::Int64; end
mutable struct Factory; handle::Ptr{Cvoid}; end
Base.unsafe_convert(::Type{Ptr{Cvoid}}, o::Factory) = o.handle
mutable struct Managed{T}; handle::Ptr{T}; end
Base.unsafe_convert(::Type{Ptr{Cvoid}}, o::Managed) = Ptr{Cvoid}(o.handle)
const _RB_CLASSES = RepliBuild.CxxClasses.Classes()
const K = RepliBuild.CxxClasses.class!
K(_RB_CLASSES, Base1, "ns::Base1")
K(_RB_CLASSES, Second, "ns::Second")
K(_RB_CLASSES, Leaf, "ns::Leaf"; bases = ((Base1, 0),))
K(_RB_CLASSES, Multi, "ns::Multi"; bases = ((Base1, 0), (Second, 8)))
K(_RB_CLASSES, Virt, "ns::Virt"; bases = ((Base1, :virtual, "Virt_as_Base1"),))
K(_RB_CLASSES, Other, "ns::Other")
K(_RB_CLASSES, Factory, "ns::Factory")
K(_RB_CLASSES, Failure, "ns::Failure"; unnamed = (("std::exception", 0),))
K(_RB_CLASSES, Strange, "ns::Strange"; unnamed = (("elsewhere::Thing", 0),))
K(_RB_CLASSES, Decl, "ns::Decl"; known = false)
K(_RB_CLASSES, shared_ptr_Box, "shared_ptr<ns::Box>"; known = false)
end

const _FO_STR = Symbol("basic_string<char, std::char_traits<char>, std::allocator<char> >")
_fo_ptr(T, a = 0x1000) = Ptr{T}(UInt(a))
_fo_managed(T) = _FOLib.Managed{T}(_fo_ptr(T))
_fo_error(f) = try f(); nothing catch e; e end
_fo_refused(f) = _fo_error(f) isa ArgumentError

@testset "An object of one class where C++ takes another" begin

@testset "names" begin
    same(a, b) = _FO_C.same_name(Symbol(a), Symbol(b))
    @test same("std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >", String(_FO_STR))
    @test same("std::string", String(_FO_STR)) && same("basic_string<char>", String(_FO_STR))
    @test !same("basic_string<char>", "basic_string<wchar_t, std::char_traits<wchar_t> >")
    @test same("vector<int, std::allocator<int> >", "std::vector<int>") && same("vector", "vector<int>")
    @test !same("vector<int>", "vector<double>") && !same("vector<int>", "deque<int>")
    @test same("array<double, 2ul>", "std::array<double, 2>") && !same("array<double, 2>", "array<double, 3>")
    @test same("vector<const Node *>", "vector<Node const*>")
    @test same("a::Outer<int>::Inner", "Inner") && !same("a::Outer<int>::Inner", "Outer<int>")
    @test same("shared_ptr<ns::Box>", "std::shared_ptr<Box>") && !same("shared_ptr<ns::Box>", "shared_ptr<ns::Lid>")
    @test !same("ns::Padded", String(_FO_STR))
end

@testset "the relation, and what it does not know" begin
    L = _FOLib
    rel(t, X) = _FO_C.relation(t, X)[1:2]
    @test rel(L.Base1, L.Base1) == (:is, 0) && rel(L.Base1, L.Leaf) == (:derives, 0)
    @test rel(L.Second, L.Multi) == (:derives, 8) && rel(L.Base1, L.Virt) == (:derives, :virtual)
    @test rel(L.Second, L.Leaf)[1] === :unrelated && rel(L.Leaf, L.Base1)[1] === :unrelated
    @test rel(_FO_STR, L.Other)[1] === :unrelated
    @test rel(Symbol("ns::Other"), L.Other) == (:is, 0)                   # by name, from another module
    @test rel(Symbol("exception"), L.Failure) == (:derives, 0)
    @test rel(Symbol("runtime_error"), L.Failure)[1] === :unknown         # a base nothing describes
    @test rel(_FO_STR, L.Failure)[1] === :unrelated                       # no string derives from there
    @test rel(_FO_STR, L.Strange)[1] === :unknown
    @test rel(L.Base1, L.Unlisted)[1] === :unknown && rel(L.Base1, L.Decl)[1] === :unknown
    @test rel(L.Decl, L.Other)[1] === :unrelated && rel(L.Base1, L.shared_ptr_Box)[1] === :unrelated
    @test rel(Cint, L.Other)[1] === :unrelated && rel(Ptr{L.Other}, L.Other)[1] === :unrelated
end

@testset "pointer_arg" begin
    L = _FOLib
    pa = _FO_J.pointer_arg
    Str = Ptr{_FO_J.Declared{_FO_STR}}
    at = Ptr{Cvoid}(UInt(0x1000))
    o = _fo_managed(L.Other)
    f = L.Factory(at)
    @testset "every owning object and Ref of another class is refused" begin
        for P in (Str, Ptr{L.Base1}, Ptr{L.shared_ptr_Box}, Ptr{L.Decl}), x in (o, f, Ref(L.Other(1, 2)))
            @test _fo_refused(() -> pa(P, x))
        end
        for P in (Ptr{Cint}, Ptr{Ptr{L.Other}})
            @test _fo_refused(() -> pa(P, o)) && _fo_refused(() -> pa(P, f))
        end
        for P in (Str, Ptr{L.Base1}, Ptr{L.shared_ptr_Box})
            @test _fo_refused(() -> pa(P, Ref(Int64(1)))) && _fo_refused(() -> pa(P, Ref(C_NULL)))
        end
        @test _fo_refused(() -> pa(Ptr{L.Leaf}, Ref(L.Base1(1))))          # a base's value is no derived object
        msg = _fo_error(() -> pa(Str, o)).msg
        @test occursin("ns::Other", msg) && occursin(String(_FO_STR), msg) && occursin("memberptr", msg)
    end
    @testset "its own class, a derived one, and the caller's word pass" begin
        @test pa(Ptr{L.Other}, o).ptr == at && pa(Ptr{L.Factory}, f).ptr == at
        @test pa(Ptr{Cvoid}, o).ptr == at
        @test pa(Ptr{L.Base1}, _fo_managed(L.Leaf)).ptr == at
        @test pa(Ptr{L.Second}, _fo_managed(L.Multi)).ptr == at + 8
        r = Ref(L.Multi(1, 2))
        @test pa(Ptr{L.Second}, r).ptr == Base.unsafe_convert(Ptr{Cvoid}, r) + 8
        # A raw pointer is the caller's word, whatever its element type: Julia's
        # arithmetic keeps it (`Ptr{Outer}(p) + offset` points at what is held there),
        # and `ccall` converts one to any other.
        for P in (Str, Ptr{L.Base1}, Ptr{L.Leaf}, Ptr{L.Second}, Ptr{L.shared_ptr_Box}, Ptr{L.Decl}, Ptr{Cint}),
            x in (_fo_ptr(L.Other), _fo_ptr(L.Base1), _fo_ptr(L.Multi), _fo_ptr(Int64))
            @test pa(P, x).ptr == at
        end
        @test pa(Ptr{L.Base1}, _fo_ptr(L.Other) + 16).ptr == at + 16
        # An allocator, a comparison: one byte nobody reads, and anything stands for it.
        @test pa(Ptr{L.Decl}, Ref(Int64(0))) isa _FO_J.PointerArg
        @test pa(Ptr{_FO_J.Declared{:exception}}, _fo_managed(L.Failure)).ptr == at
        for P in (Str, Ptr{L.Base1}, Ptr{L.Decl})
            @test pa(P, at).ptr == at && pa(P, _fo_ptr(UInt8)).ptr == at && pa(P, C_NULL).ptr == C_NULL
            @test pa(P, _fo_managed(L.Unlisted)).ptr == at                # a class no wrapper listed
            @test pa(Ptr{L.Unlisted}, o).ptr == at && pa(Ptr{_FO_J.Opaque}, o).ptr == at    # a position nothing names
            b = Ref(ntuple(_ -> 0x00, 32))
            @test pa(P, b).ptr == Base.unsafe_convert(Ptr{Cvoid}, b)
        end
        e = _fo_error(() -> pa(Ptr{L.Base1}, _fo_managed(L.Virt)))
        @test e isa ArgumentError && occursin("Virt_as_Base1", e.msg)
        # A struct read as the numbers in it.
        @test pa(Ptr{Cint}, _fo_ptr(L.Other)).ptr == at
    end
    @testset "a held object, and RepliBuild's own" begin
        T = NTuple{32, UInt8}
        held(name, T, x) = (k = _FO_O.Kind(name, sizeof(T), 8, false, true, true, "e", "c", "m");
                            k.process = _FO_O._PROCESS[]; h = _FO_O.Owned{T}(k); setfield!(h, :bytes, x); _FO_O.born!(h))
        s = held(String(_FO_STR), T, ntuple(_ -> 0x00, 32))
        v = held("vector<int, std::allocator<int> >", T, ntuple(_ -> 0x00, 32))
        x = held("ns::Other", L.Other, L.Other(1, 2))
        m = held("ns::Multi", L.Multi, L.Multi(1, 2))
        own(h) = Ptr{Cvoid}(pointer_from_objref(h))
        @test pa(Str, s).ptr == own(s) && pa(Str, Ref(s)).ptr == own(s)
        @test _fo_refused(() -> pa(Str, v)) && _fo_refused(() -> pa(Str, x)) && _fo_refused(() -> pa(Str, Ref(x)))
        @test pa(Ptr{L.Second}, m).ptr == own(m) + 8 && _fo_refused(() -> pa(Ptr{L.Second}, x))
        @test _fo_refused(() -> pa(Ptr{L.shared_ptr_Box}, x))
        os = held("basic_ostringstream<char>", T, ntuple(_ -> 0x00, 32))
        @test pa(Ptr{_FO_J.Declared{Symbol("basic_ostream<char, std::char_traits<char> >")}}, os).ptr == own(os)
        cs = RepliBuild.STLWrappers.CppString(at, false, Dict{String,String}())
        cv = RepliBuild.STLWrappers.CppVector{Cint}(at, false, Dict{String,String}())
        Vec = Ptr{_FO_J.Declared{Symbol("vector<int, std::allocator<int> >")}}
        @test pa(Str, cs).ptr == at && pa(Vec, cv).ptr == at
        @test _fo_refused(() -> pa(Str, cv)) && _fo_refused(() -> pa(Vec, cs)) && _fo_refused(() -> pa(Ptr{L.Other}, cs))
        # Taken by value the type's name is the kind's.
        @test _fo_refused(() -> _FO_J.named_value(Symbol("vector<int>"), T, o))
        @test _fo_refused(() -> _FO_J.named_value(Symbol("vector<int>"), T, Ref(L.Other(1, 2))))
        @test _FO_J.named_value(Symbol("vector<int>"), T, at).ptr == at
        @test _FO_J.named_value(Symbol("vector<int>"), T, _fo_ptr(L.Other)).ptr == at
        # ...and its own objects pass, one of a derived class at its base's part.
        @test _FO_J.named_value(Symbol("ns::Other"), L.Other, o).ptr == at
        @test _FO_J.named_value(Symbol("ns::Other"), L.Other, _fo_ptr(L.Other)).ptr == at
        @test _FO_J.named_value(Symbol("shared_ptr<ns::Box>"), NTuple{16, UInt8}, _fo_ptr(L.shared_ptr_Box)).ptr == at
        @test _FO_J.named_value(Symbol("ns::Second"), L.Second, _fo_managed(L.Multi)).ptr == at + 8
        # At a struct no wrapper listed nothing is known; a number is no object.
        @test pa(Ptr{L.Unlisted}, cs).ptr == at && _fo_refused(() -> pa(Ptr{Cint}, cs))
    end
    @testset "an object of the position's own class costs no check" begin
        ir = sprint(io -> code_llvm(io, pa, Tuple{Type{Ptr{L.Other}}, Ptr{L.Other}}; debuginfo = :none))
        @test !occursin("gcframe", ir) && !occursin("relation", ir) && !occursin("unrelated", ir)
    end
end

@testset "what the wrapper is written with" begin
    d = _FO_W._declared_pointer
    @test d("vector<int, std::allocator<int> >") == "Ptr{RepliBuild.JITManager.Declared{:var\"vector<int, std::allocator<int> >\"}}"
    for n in ("", "void", "Node *", "(lambda at /home/x.cpp:3:4)", "S::(unnamed struct)")
        @test d(n) == "Ptr{RepliBuild.JITManager.Opaque}"
    end
    text = _FO_W._class_table_chunk([("A", "ns::A", Tuple{String,Any,String}[], Tuple{String,Any}[], true),
        ("B", "ns::B", Tuple{String,Any,String}[("A", 0, ""), ("C", :virtual, "B_as_C")], Tuple{String,Any}[("std::exception", 8)], true),
        ("C", "ns::C", Tuple{String,Any,String}[], Tuple{String,Any}[], false)])
    m = Module(:_FOTable)
    Core.eval(m, :(import RepliBuild; struct A end; struct B end; struct C end))
    include_string(m, text)
    c = Core.eval(m, :(RepliBuild.CxxClasses.class_of(B)))
    @test c.name === Symbol("ns::B") && c.known && c.unnamed == [(Symbol("std::exception"), 8)]
    @test [(nameof(b), at, h) for (b, at, h) in c.bases] == [(:A, 0, Symbol("")), (:C, :virtual, :B_as_C)]
    @test !Core.eval(m, :(RepliBuild.CxxClasses.class_of(C))).known
    @test _FO_W._class_table_chunk([]) == ""
end

@testset "a string object beside a const std::string& overload" begin
    P = _FO_W._STD_STRING_PARAM
    ref(n, p = "s") = "function $n($p::Any, n::Integer)\n    return x(RepliBuild.JITManager.pointer_arg(Ptr{RepliBuild.JITManager." *
                      "Declared{:var\"$(_FO_STR)\"}}, $p))\nend\n"
    cref = "function f(s::$P, n::Integer)\n    return y(s)\nend\n"
    chunks = [cref, ref("f"), ref("alone")]
    @test _FO_W._string_object_twins!(chunks) == ["f"]
    @test chunks[1] == cref && chunks[3] == ref("alone")
    @test occursin("f(s::Union{RepliBuild.StdStrings.StdString, RepliBuild.STLWrappers.CppString}, n::Integer) =\n" *
                   "    Base.invoke(f, Base.Tuple{Any, Integer}, s, n)\n", chunks[2])
    # Dispatch: a Julia string and a pointer to the first, a string object to its twin.
    m = Module(:_FOTwin)
    Core.eval(m, :(import RepliBuild; x(a) = :ref; y(a) = :cref))
    include_string(m, replace(join(chunks[1:2]), r"RepliBuild\.JITManager\.pointer_arg\([^\n]*, s\)\)" => "s)"))
    call(a) = Base.invokelatest(getglobal(m, :f), a, 1)
    cs = RepliBuild.STLWrappers.CppString(C_NULL, false, Dict{String,String}())
    @test call("a") === :cref && call(C_NULL) === :cref && call(cs) === :ref && call(Ref(1)) === :ref
    # Another parameter tells the two apart: left alone.
    other = [replace(cref, "n::Integer" => "n::Cdouble"), ref("f")]
    @test isempty(_FO_W._string_object_twins!(other))
    # What takes `Any` there is no string.
    vec = [cref, replace(ref("f"), String(_FO_STR) => "vector<char>")]
    @test isempty(_FO_W._string_object_twins!(vec))
end

end
