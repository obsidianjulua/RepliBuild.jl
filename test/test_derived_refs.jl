#!/usr/bin/env julia
# test/test_derived_refs.jl — a reference to a base class takes an object of a
# derived class, and the upcast helpers take every object a caller holds
# (2026-12-12).
#
# A `const Base&` (or `Base&`) parameter was typed `Ref{Base}` (or the union a
# held class's reference takes), so a `Ptr{Derived}`, a `Ref` of a derived
# struct, a held or `Managed` derived object were all a `MethodError` (the
# Hub's jsoncpp `writeString(const StreamWriter::Factory&, …)`, eigen's
# expression operators, poco's streams), and a caller converted the pointer by
# hand, right only where the base is at offset 0. And `<Derived>_as_<Base>`
# read `obj.handle`, which a held object (`Owned`) has not (yaml-cpp's
# `iterator_value`).
#
#   * `_class_ref_name`, `_ancestor_offsets`, `_class_ref_overlaps`: which
#     reference positions take derived objects, and where each base is;
#   * `_strict_param_spelling` with `derived`: the strict spelling of such a
#     position, in the prediction and the loop;
#   * `JITManager.pointer_arg(ClassRef{T}, x)`: what passes, at which address;
#   * `JITManager.object_address`: what an upcast helper takes;
#   * the generator on synthetic metadata.
#
# No toolchain.
#
# Negative checks: make `_class_ref` in GeneratorCpp answer `nothing` and "the
# wrapper" fails (`s::Ref{Shape}`); make `_as_base` ignore the offset and the
# runtime testset fails on the second base; restore the helper's
# `obj.handle` and "object_address" is not called.

using Test
using Libdl
using RepliBuild

const _DR_W = RepliBuild.Wrapper
const _DR_J = RepliBuild.JITManager
const _DR_O = RepliBuild.CxxObjects

@testset "which references take derived objects" begin
    @testset "_class_ref_name" begin
        @test _DR_W._class_ref_name("const Shape &", "Ref{Shape}") == "Shape"
        @test _DR_W._class_ref_name("Shape&", "Ref{Shape}") == "Shape"
        @test _DR_W._class_ref_name("const Shape&&", "Ref{Shape}") === nothing   # a caller gives it up
        @test _DR_W._class_ref_name("const Shape *", "Ptr{Shape}") === nothing   # a pointer: as it was
        @test _DR_W._class_ref_name("const Shape &", "Ptr{Cvoid}") === nothing
    end

    @testset "_ancestor_offsets" begin
        bases = Dict(
            "Circle" => [("Shape", false, 0)],                       # primary
            "Item" => [("Named", false, 0), ("Counted", false, 32)], # second base at 32
            "Sub" => [("Item", false, 0)],                           # through a primary chain
            "Left" => [("VB", true, 0)],                             # virtual
            "Diamond" => [("Left", false, 0), ("Right", false, 16)],
            "Right" => [("VB", true, 0)],
            "Both" => [("LC", false, 0), ("RC", false, 8)],
            "LC" => [("Counted", false, 0)], "RC" => [("Counted", false, 0)])
        of(k) = _DR_W._ancestor_offsets(k, x -> get(bases, x, Tuple{String,Bool,Int}[]))
        @test of("Circle") == Dict("Shape" => 0)
        @test of("Item") == Dict("Named" => 0, "Counted" => 32)
        @test of("Sub") == Dict("Item" => 0, "Named" => 0, "Counted" => 32)
        @test of("Left") == Dict("VB" => :virtual)
        @test of("Diamond") == Dict("Left" => 0, "Right" => 16, "VB" => :virtual)   # one virtual base
        @test of("Both") == Dict("LC" => 0, "RC" => 8, "Counted" => :ambiguous)    # two of them
        @test of("Shape") == Dict{String,Any}()
    end

    @testset "_class_ref_overlaps" begin
        f(name, mangled, params) = Dict{String,Any}("name" => name, "mangled" => mangled, "class" => "",
            "is_method" => false, "parameters" => Any[Dict{String,Any}("name" => "a", "c_type" => c, "julia_type" => j)
                                                        for (c, j) in params])
        class_of(c, ct) = _DR_W._class_ref_name(c, ct)
        related(n) = n == "Shape" ? Set(["Shape", "Circle"]) : Set([n])
        ov(fs) = _DR_W._class_ref_overlaps(fs, (j, c) -> j, class_of, related)
        r = f("touch", "_Z5touchRK5Shape", [("const Shape &", "Ref{Shape}")])
        # beside a pointer to a derived class: the reference keeps `Ref{Shape}`
        @test ov(Any[r, f("touch", "_Z5touchP6Circle", [("Circle *", "Ptr{Circle}")])]) ==
              Dict("_Z5touchRK5Shape" => Set([1]))
        # ...and to the class itself
        @test ov(Any[r, f("touch", "_Z5touchP5Shape", [("Shape *", "Ptr{Shape}")])]) ==
              Dict("_Z5touchRK5Shape" => Set([1]))
        # beside a pointer to an unrelated class, a `void*`, an int: no overlap
        @test isempty(ov(Any[r, f("touch", "_Z5touchP1U", [("U *", "Ptr{U}")])]))
        @test isempty(ov(Any[r, f("touch", "_Z5touchPv", [("void *", "Ptr{Cvoid}")])]))
        @test isempty(ov(Any[r, f("touch", "_Z5touchi", [("int", "Cint")])]))
        @test isempty(ov(Any[r]))
    end
end

@testset "the spelling of a reference to a class others derive from" begin
    # as `_type_name_bound`: a composed type resolves through its parts
    bound = t -> occursin(r"[{}<>,\s\.]", t) || t in ("Shape", "Circle", "Square", "Counted", "Item", "Named")
    owners = t -> t == "Item" ? ["ManagedItem", "RepliBuild.CxxObjects.Owned{Item}"] :
                  t == "Circle" ? ["ManagedCircle"] : String[]
    one = t -> t == "Counted" ? ["Item"] : String[]
    two = t -> t == "Shape" ? ["Circle", "Square"] : String[]
    sp(t, d) = _DR_W._strict_param_spelling(t; bound, owners, derived = d)

    # no derived class: as it always was
    @test sp("Ref{Shape}", _ -> String[]) == "Ref{Shape}"
    @test sp("Ref{Counted}", _ -> String[]) == "Ref{Counted}"
    # one derived class, which is held (`Owned`) and made with `new`
    @test sp("Ref{Counted}", one) ==
          "Union{Ref{Counted}, Ref{Item}, ManagedItem, RepliBuild.CxxObjects.Owned{Item}, " *
          "Base.RefValue{RepliBuild.CxxObjects.Owned{Item}}}"
    # two derived classes
    @test sp("Ref{Shape}", two) == "Union{Ref{Shape}, Ref{Circle}, ManagedCircle, Ref{Square}}"
    # a class with ownership facts of its own: what its position took stays
    held = "Union{Ref{Item}, RepliBuild.CxxObjects.Owned{Item}, Base.RefValue{RepliBuild.CxxObjects.Owned{Item}}, ManagedItem}"
    @test sp(held, _ -> String[]) == held
    sub = t -> t == "Item" ? ["Sub"] : String[]
    @test sp(held, sub) == "Union{Ref{Item}, RepliBuild.CxxObjects.Owned{Item}, " *
                           "Base.RefValue{RepliBuild.CxxObjects.Owned{Item}}, ManagedItem}"   # `Sub` has no type
    @test sp(held, t -> t == "Item" ? ["Named"] : String[]) ==
          "Union{Ref{Item}, RepliBuild.CxxObjects.Owned{Item}, Base.RefValue{RepliBuild.CxxObjects.Owned{Item}}, " *
          "ManagedItem, Ref{Named}}"
    # a pointer parameter is not touched by it
    @test sp("Ptr{Shape}", _ -> String[]) == "Union{Ptr{Shape}, Ref{Shape}, AbstractVector{Shape}}"

    # the loop's one function: relaxed `Any`, strict with the derived classes
    os(t, strict, recv, cref) = _DR_W._object_param_spelling(t, strict, recv, cref; bound, owners,
                                                             is_enum = _ -> false, derived = _ -> ["Square"],
                                                             ref_derived = two)
    @test os("Ref{Shape}", false, false, "Shape") == "Any"
    @test os("Ref{Shape}", false, false, nothing) == "Ref{Shape}"           # not such a reference: as it was
    @test os("Ref{Shape}", true, false, "Shape") == sp("Ref{Shape}", two)
    @test os("Ptr{Shape}", true, true, nothing) == sp("Ptr{Shape}", _ -> ["Square"])   # a receiver: its own

    # the more derived class's overload is the more specific method
    @eval module _DRDispatch
        struct Shape; t::Cint; end
        struct Circle; t::Cint; end
        f(x::Union{Ref{Shape}, Ref{Circle}}) = :shape
        f(x::Ref{Circle}) = :circle
    end
    D = getfield(@__MODULE__, :_DRDispatch)
    @test D.f(Ref(D.Circle(1))) === :circle
    @test D.f(Ref(D.Shape(1))) === :shape
end

@testset "the overload prediction" begin
    fn(name, mangled, c, j) = Dict{String,Any}("name" => name, "mangled" => mangled, "demangled" => "$name()",
        "class" => "", "is_method" => false, "is_vararg" => false,
        "parameters" => Any[Dict{String,Any}("name" => "a", "c_type" => c, "julia_type" => j)],
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint"))
    spellings = Dict("Shape" => "Union{Ref{Shape}, Ref{Circle}}", "Counted" => "Union{Ref{Counted}, Ref{Item}}")
    cref(m, i, c, ct, sig) = (n = _DR_W._class_ref_name(c, ct); n === nothing ? nothing : get(spellings, n, nothing))
    pred(fs) = _DR_W._integer_width_overloads(fs, Set{String}(), (jt, ct) -> String(jt); class_ref = cref)
    a = fn("kind", "_Z4kindRK5Shape", "const Shape &", "Ref{Shape}")
    b = fn("kind", "_Z4kindRK7Counted", "const Counted &", "Ref{Counted}")
    # alone: relaxed, so nothing strict
    @test pred(Any[a]) == Dict{String,Set{Int}}()
    # two references to different classes: one Julia signature relaxed, so both strict
    @test pred(Any[a, b]) == Dict("_Z4kindRK5Shape" => Set([1]), "_Z4kindRK7Counted" => Set([1]))
    # beside an integer overload: different kinds, nothing strict
    @test pred(Any[a, fn("kind", "_Z4kindi", "int", "Cint")]) == Dict{String,Set{Int}}()
    # without the rule: `Ref{Shape}` and `Ref{Counted}` were two kinds
    @test _DR_W._integer_width_overloads(Any[a, b], Set{String}(), (jt, ct) -> String(jt)) == Dict{String,Set{Int}}()
end

# Synthetic classes for the runtime: `Item` begins with a `Named` and has a
# `Counted` 16 bytes in; `Left` has `VB` as a virtual base.
module _DRT
import RepliBuild
struct Named; a::Int64; b::Int64; end
struct Counted; count::Cint; end
struct Item; a::Int64; b::Int64; count::Cint; end
struct Unrelated; x::Cint; end
struct VB; v::Cint; end
struct Left; p::Ptr{Cvoid}; v::Cint; end
mutable struct ManagedItem; handle::Ptr{Item}; end
Base.unsafe_convert(::Type{Ptr{Cvoid}}, m::ManagedItem) = Ptr{Cvoid}(m.handle)
mutable struct Gizmo; handle::Ptr{Cvoid}; end                 # a factory struct: the class's own name
Base.unsafe_convert(::Type{Ptr{Cvoid}}, g::Gizmo) = g.handle
mutable struct HandleOnly; handle::Ptr{Cvoid}; end             # an unrelated object with a handle
RepliBuild.JITManager.base_offset(::Type{Counted}, ::Type{Item}) = 16
RepliBuild.JITManager.base_offset(::Type{Named}, ::Type{Item}) = 0
RepliBuild.JITManager.base_offset(::Type{Named}, ::Type{Gizmo}) = 0
RepliBuild.JITManager.base_offset(::Type{VB}, ::Type{Left}) = RepliBuild.JITManager.NotStatic(:virtual, :Left_as_VB)
end

@testset "pointer_arg(ClassRef{T}, x)" begin
    T = _DRT
    at(C, x) = _DR_J.pointer_arg(_DR_J.ClassRef{C}, x).ptr
    item = Ref(T.Item(1, 2, Cint(7)))
    pi = Base.unsafe_convert(Ptr{T.Item}, item)
    GC.@preserve item begin
        # the class itself, a base it begins with, a second base moved to its part
        @test at(T.Item, pi) == Ptr{Cvoid}(pi)
        @test at(T.Named, pi) == Ptr{Cvoid}(pi)
        @test at(T.Counted, pi) == Ptr{Cvoid}(pi) + 16
        @test unsafe_load(Ptr{T.Counted}(at(T.Counted, pi))).count == 7
        # a `Ref` of the struct
        @test at(T.Counted, item) == Ptr{Cvoid}(pi) + 16
        # an untyped pointer: the caller's word, as it is
        @test at(T.Counted, Ptr{Cvoid}(pi)) == Ptr{Cvoid}(pi)
    end
    # a null pointer stays null
    @test at(T.Counted, Ptr{T.Item}(0)) == C_NULL
    # an owning object, by the class its handle names
    m = T.ManagedItem(Ptr{T.Item}(UInt(0x1000)))
    @test _DR_J.held_class(T.ManagedItem) === T.Item
    @test at(T.Counted, m) == Ptr{Cvoid}(UInt(0x1010))
    g = T.Gizmo(Ptr{Cvoid}(UInt(0x2000)))
    @test _DR_J.held_class(T.Gizmo) === T.Gizmo
    @test at(T.Named, g) == Ptr{Cvoid}(UInt(0x2000))
    # an object a call returned (`Owned`)
    k = _DR_O.Kind("Item", sizeof(T.Item), 8, false, true, true, "", "", "")
    o = _DR_O.live!(_DR_O.Owned{T.Item}(k))
    GC.@preserve o begin
        @test at(T.Counted, o) == Ptr{Cvoid}(pointer_from_objref(o)) + 16
        @test at(T.Counted, Ref(o)) == Ptr{Cvoid}(pointer_from_objref(o)) + 16
        @test at(T.Item, o) == Ptr{Cvoid}(pointer_from_objref(o))
    end
    # refused: an unrelated pointer, `Ref`, held object, owning object, value
    E = MethodError
    @test_throws E at(T.Counted, Ptr{T.Unrelated}(UInt(0x10)))
    @test_throws E at(T.Counted, Ref(T.Unrelated(Cint(1))))
    @test_throws E at(T.Counted, Ref(1))
    @test_throws E at(T.Unrelated, o)
    @test_throws E at(T.Counted, T.HandleOnly(Ptr{Cvoid}(UInt(0x10))))
    @test_throws E at(T.Counted, T.Item(1, 2, Cint(3)))          # a value: `Ref(x)` is the address
    @test_throws E at(T.Counted, "text")
    @test_throws E at(T.Counted, [T.Item(1, 2, Cint(3))])        # no array at a reference
    # a virtual base: the helper's, named
    err = try at(T.VB, Ptr{T.Left}(UInt(0x10))); nothing catch e; e end
    @test err isa ArgumentError && occursin("Left_as_VB", sprint(showerror, err))
    # the refusal's hint says what such a reference takes
    msg = sprint(showerror, try at(T.Counted, Ptr{T.Unrelated}(UInt(0x10))) catch e; e end)
    @test occursin("derived class", msg)
end

@testset "object_address: what an upcast helper takes" begin
    T = _DRT
    p = Ptr{T.Item}(UInt(0x4000))
    @test _DR_J.object_address(T.Item, p) == Ptr{Cvoid}(UInt(0x4000))
    @test _DR_J.object_address(T.Item, Ptr{Cvoid}(UInt(0x4000))) == Ptr{Cvoid}(UInt(0x4000))
    @test _DR_J.object_address(T.Item, Ptr{T.Unrelated}(UInt(0x4000))) == Ptr{Cvoid}(UInt(0x4000))  # any `Ptr`, as before
    @test _DR_J.object_address(T.Counted, p) == Ptr{Cvoid}(UInt(0x4010))                      # a derived pointer, moved
    @test _DR_J.object_address(T.Item, T.ManagedItem(p)) == Ptr{Cvoid}(UInt(0x4000))
    @test _DR_J.object_address(T.Item, T.HandleOnly(Ptr{Cvoid}(UInt(0x5000)))) == Ptr{Cvoid}(UInt(0x5000))  # `.handle`, as before
    k = _DR_O.Kind("Item", sizeof(T.Item), 8, false, true, true, "", "", "")
    o = _DR_O.live!(_DR_O.Owned{T.Item}(k))
    GC.@preserve o @test _DR_J.object_address(T.Item, o) == Ptr{Cvoid}(pointer_from_objref(o))
    r = Ref(T.Item(1, 2, Cint(3)))
    GC.@preserve r @test _DR_J.object_address(T.Item, r) == Base.unsafe_convert(Ptr{Cvoid}, r)
    err = try _DR_J.object_address(T.VB, Ptr{T.Left}(UInt(0x10))); nothing catch e; e end
    @test err isa ArgumentError
end

@testset "the wrapper" begin
    dir = mktempdir()
    write(joinpath(dir, "replibuild.toml"), """
    [project]
    name = "derivedrefs"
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
    member(n, off = 0) = Dict{String,Any}("name" => n, "c_type" => "int", "julia_type" => "Cint", "offset" => "0x$(string(off, base = 16))", "size" => 4)
    rec(name, size; bases = Any[], members = Any[member("v")]) = Dict{String,Any}("name" => name, "kind" => "struct",
        "byte_size" => "0x$(string(size, base = 16))", "base_classes" => bases, "members" => members)
    base(t, off; virtual = false) = Dict{String,Any}("name" => t, "type" => t, "offset" => off, "virtual" => virtual,
                                                     (virtual ? ("vbase_vtable_offset" => -24,) : ())...)
    fn(name, mangled, params; noexcept = false) = Dict{String,Any}(
        "name" => name, "mangled" => mangled, "demangled" => "$name()", "class" => "", "is_method" => false,
        "is_vararg" => false, "is_noexcept" => noexcept, "nounwind" => noexcept, "exported" => true,
        "parameters" => Any[Dict{String,Any}("name" => n, "c_type" => c, "julia_type" => j) for (n, c, j) in params],
        "return_type" => Dict{String,Any}("c_type" => "int", "julia_type" => "Cint"))
    meta = Dict{String,Any}(
        "functions" => Any[
            fn("read_id", "_Z7read_idRK5Shape", [("s", "const Shape &", "Ref{Shape}")]),
            fn("read_fast", "_Z9read_fastRK5Shape", [("s", "const Shape &", "Ref{Shape}")]; noexcept = true),
            fn("count_of", "_Z8count_ofRK7Counted", [("c", "const Counted &", "Ref{Counted}")]),
            fn("own", "_Z3ownRK4Lone", [("l", "const Lone &", "Ref{Lone}")]),
            fn("kind", "_Z4kindRK5Shape", [("s", "const Shape &", "Ref{Shape}")]),
            fn("kind", "_Z4kindRK7Counted", [("c", "const Counted &", "Ref{Counted}")])],
        "globals" => Dict{String,Any}(),
        "struct_definitions" => Dict{String,Any}(
            "Shape" => rec("Shape", 4), "Lone" => rec("Lone", 4),
            "Circle" => rec("Circle", 8; bases = Any[base("Shape", 0)], members = Any[member("r", 4)]),
            "Named" => rec("Named", 4), "Counted" => rec("Counted", 4),
            "Item" => rec("Item", 8; bases = Any[base("Named", 0), base("Counted", 4)], members = Any[]),
            "VB" => rec("VB", 4),
            "Left" => rec("Left", 16; bases = Any[base("VB", 0; virtual = true)], members = Any[])),
        "record_abi" => Dict{String,Any}())
    code = first(_DR_W.generate_introspective_module_cpp(cfg, libref, meta, "DerivedRefs",
                                                         _DR_W.create_type_registry(cfg), true))
    heads(name) = sort!([String(m.captures[1]) for m in eachmatch(Regex("^function " * name * "\\(([^\\n]*?)\\)(?:::[^\\n]*)?\$", "m"), code)])
    # relaxed where no overload set disagrees, checked by `ClassRef`
    @test heads("read_id") == ["s::Any"]
    @test occursin("RepliBuild.JITManager.pointer_arg(RepliBuild.JITManager.ClassRef{Shape}, s)", code)
    @test heads("count_of") == ["c::Any"]
    # the plain call converts before `ccall`, which passes it at `Ref{Shape}`
    @test occursin(r"function read_fast\(s::Any\)::Cint\n\s*s_c = RepliBuild\.JITManager\.pointer_arg\(RepliBuild\.JITManager\.ClassRef\{Shape\}, s\)\n\s*return ccall\(\(:_Z9read_fastRK5Shape, LIBRARY_PATH\), Cint, \(Ref\{Shape\},\), s_c\)", code)
    # a class nothing derives from: as it was
    @test heads("own") == ["l::Ref{Lone}"]
    # the overload set: each takes its class and the classes derived from it
    @test heads("kind") == ["c::Union{Ref{Counted}, Ref{Item}}", "s::Union{Ref{Shape}, Ref{Circle}}"]
    # where each base is in the derived objects the text needs
    @test occursin("RepliBuild.JITManager.base_offset(::Type{Counted}, ::Type{Item}) = 4\n", code)
    @test occursin("RepliBuild.JITManager.base_offset(::Type{Shape}, ::Type{Circle}) = 0\n", code)
    @test !occursin("base_offset(::Type{Named}", code)          # no reference to `Named` in the text
    # the upcast helpers take every object a caller holds, and return the typed pointer
    @test occursin(r"function Item_as_Counted\(obj\)::Ptr\{Counted\}\n\s*p = RepliBuild\.JITManager\.object_address\(Item, obj\)\n\s*return p \+ 4", code)
    @test occursin(r"function Left_as_VB\(obj\)::Ptr\{VB\}\n\s*p = RepliBuild\.JITManager\.object_address\(Left, obj\)", code)
    @test !occursin("obj.handle", code)
    @test allunique(_DR_W._method_sig_keys(code))
    ex = Meta.parseall(code)
    @test !any(a -> a isa Expr && a.head in (:incomplete, :error), ex.args)
    # it loads, and the reference takes a derived object at its base part
    mod = Module(:DerivedRefsLoad)
    Core.eval(mod, :(using RepliBuild))
    Base.include_string(mod, code)
    W = getfield(mod, :DerivedRefs)
    it = Ref(W.Item())
    GC.@preserve it begin
        p = Base.unsafe_convert(Ptr{W.Item}, it)
        @test _DR_J.pointer_arg(_DR_J.ClassRef{W.Counted}, p).ptr == Ptr{Cvoid}(p) + 4
        @test W.Item_as_Counted(it) == Ptr{W.Counted}(Ptr{Cvoid}(p) + 4)
    end
end
