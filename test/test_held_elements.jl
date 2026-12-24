# =============================================================================
# C++ containers read where they are, and containers that last (2026-12-23)
#
# What the build states for it (a contiguous block, one that may be written, a lookup by
# key), what a wrapper says (which type an object and a pointer are containers of, the
# makers and their names), and the runtime (`CxxElements`) over stand-ins for the build's
# functions: a view asks the object every time, so a container that moved, shrank or is
# gone is read as it is or is an error. No toolchain; the live half is
# test_held_elements_live.jl.
#
# Negative checks (2026-12-23), each undone:
#   * `_element_address` without its bounds check: "a view of an array" fails;
#   * `Entry` answering with the address it was made with: "what the library took out" fails.
# =============================================================================

using Test
using RepliBuild

const _HE_E = RepliBuild.CxxElements
const _HE_O = RepliBuild.CxxObjects
const _HE_A = RepliBuild.CxxArrays
const _HE_C = RepliBuild.CxxContainers
const _HE_M = RepliBuild.CxxMembers
const _HE_W = RepliBuild.Wrapper
const _HE_U = RepliBuild.OwnershipUnit
const _HE_STR = "std::__cxx11::basic_string<char, std::char_traits<char>, std::allocator<char> >"
const _HE_VEC = "vector<int, std::allocator<int> >"
const _HE_MAP = "std::map<$_HE_STR, int, std::less<$_HE_STR >, std::allocator<std::pair<$_HE_STR const, int> > >"

@testset "the build: what one compiled row says" begin
    @test _HE_U.CONTAINER_VERSION == _HE_C.CONVENTION && 1 in _HE_C.SERVED      # the older one is a part of it
    f = (version = _HE_U.CONTAINER_VERSION, kind = 1, flags = _HE_U.CTR_BUILDS | _HE_U.CTR_BLOCK | _HE_U.CTR_WRITES,
         parts = [(class = 1, size = 4, align = 4, kind = 2)])
    d = _HE_U.container_described(f, ["lib::Bag", "int"])
    @test (d["builds"], d["assigns"], d["block"], d["writes"], d["finds"]) == (true, false, true, true, false)
    # A container returned by a reference that is not `const` is asked about too.
    fn(ret) = Dict{String,Any}("name" => "f", "mangled" => "_Z1fv", "demangled" => "ns::f()", "class" => "", "is_method" => false,
                               "parameters" => Any[], "return_type" => Dict{String,Any}("c_type" => ret, "julia_type" => "Ptr{Cvoid}"))
    asked(ret) = [r["key"] for r in _HE_U.plan(Any[fn(ret)], Dict{String,Any}(), Dict{String,Any}(); demangle = _ -> nothing)["candidates"]]
    @test unique(asked("$_HE_VEC&")) == [_HE_VEC] && unique(asked("map<int, int>&")) == ["map<int, int>"]
    @test isempty(asked("$_HE_VEC*"))
end

@testset "a maker's name" begin
    t = _HE_W._maker_type
    @test t(_HE_STR) == "std::string"
    @test t("std::" * _HE_VEC) == "std::vector<int>"
    @test t(_HE_MAP) == "std::map<std::string, int>"
    @test t("std::set<$_HE_STR, lib::NoCase, std::allocator<$_HE_STR > >") == "std::set<std::string, lib::NoCase>"
    @test t("std::unordered_map<int, double, std::hash<int>, std::equal_to<int>, std::allocator<std::pair<int const, double> > >") ==
          "std::unordered_map<int, double>"
    @test t("std::vector<int, lib::Arena<int> >") == "std::vector<int, lib::Arena<int>>"     # its own allocator is said
    @test t("std::set<int, std::less<long>, std::allocator<int> >") == "std::set<int, std::less<long>>"
    @test t("lib::Pt const*") == "lib::Pt const*"

    kind(id, key; size = 24) = (id = id, key = key, size = size)
    array(id, key; builds = true, jtype = "Vector{Int32}") = (key = key, kind = kind(id, key), jtype = jtype, builds = builds)
    ctr(id, type, form; builds = true, jtype = "Dict{String, Int32}", key = replace(type, r"^\w+::" => "")) =
        (container = true, key = key, kind = kind(id, key; size = 48), jtype = jtype, form = form, builds = builds, node = (name = type, kinds = Any[]))
    names(plans; kw...) = (r = _HE_W._container_makers(plans; kw...); ([m.name for m in r[1]], r[2]))
    @test names([array(1, _HE_VEC), ctr(2, _HE_MAP, "map")]) == (["std_map_std_string_int", "std_vector_int"], Dict{String,Vector{String}}())
    # One type under two spellings is one maker, of the first.
    (ms, _) = _HE_W._container_makers([array(4, "std::" * _HE_VEC), array(3, _HE_VEC)])
    @test only(ms).plan.kind.id == 3
    fixed(n) = "vector<std::array<int, $n>, std::allocator<std::array<int, $n> > >"
    @test names([array(1, fixed("2UL")), array(2, fixed("2ul"))]) == (["std_vector_std_array_int_2"], Dict{String,Vector{String}}())
    # Two types that come out as one name have none; each is said.
    two = [ctr(1, "std::map<int, ns::A>", "map"), ctr(2, "std::map<int, ns_A>", "map")]
    @test names(two) == (String[], Dict("std_map_int_ns_A" => ["std::map<int, ns::A>", "std::map<int, ns_A>"]))
    # A library's own; a name of the library's; what cannot be built, and a value.
    (ms, _) = _HE_W._container_makers([ctr(1, "lib::Bag", "range")]; struct_of = _ -> "Bag")
    @test (only(ms).name, only(ms).T) == ("make_Bag", "Bag")
    @test names([array(1, _HE_VEC)]; taken = Set(["std_vector_int"]))[1] == ["make_std_vector_int"]
    @test names([array(1, _HE_VEC; builds = false), ctr(2, "std::optional<int>", "optional")])[1] == String[]
    @test only(names([array(1, "vector<int>")]; scope_of = _ -> "vec")[1]) == "make_vector_int"

    @testset "the text" begin
        plans = [array(1, _HE_VEC), ctr(2, "lib::Bag", "range"; jtype = "Vector{Int32}")]
        (ms, shared) = _HE_W._container_makers(vcat(plans, two .|> p -> merge(p, (kind = kind(p.kind.id + 10, p.key),))))
        text = _HE_W._held_containers_section(plans, Dict("x&" => (1, "Ptr{_RB_AT_1{true}}")), ms, shared, p -> p.key == "Bag" ? ("Bag",) : ())
        ex = Meta.parseall(text)
        @test !any(a -> a isa Expr && a.head in (:error, :incomplete), ex.args)
        @test occursin("RepliBuild.CxxElements.holds!(_RB_ARR_1, Vector{Int32})\nstruct _RB_AT_1{W} <: RepliBuild.CxxElements.At{W} end\n", text)
        @test occursin("contents(::Core.Type{Bag}) = ", text) && !occursin("_RB_AT_2", text)
        @test occursin("\nstd_vector_int(x = ()) = RepliBuild.CxxElements.lasting(Vector{Int32}, NTuple{24, UInt8}, _RB_ARR_1, x)\n", text)
        @test occursin("# No `std_map_int_ns_A` makes a container that lasts", text)
        # A library with none, and metadata from before containers were described.
        @test _HE_W._held_containers_section(Any[], Dict{String,Any}(), Any[], Dict{String,Any}(), _ -> ()) == ""
    end
end

@testset "a returned pointer says what it points at" begin
    plan = (key = _HE_VEC, kind = (id = 7,), jtype = "Vector{Int32}")
    of(c) = occursin("vector<int", c) ? plan : nothing
    fns = Any[Dict{String,Any}("return_type" => Dict{String,Any}("c_type" => c)) for c in
              ("$_HE_VEC&", "const $_HE_VEC&", "$_HE_VEC*", "const $_HE_VEC*", _HE_VEC, "$_HE_VEC&&", "$_HE_VEC**", "int*", "void")]
    got = _HE_W._returned_container_pointers(fns, Set{String}(), _HE_W._sanitize_cpp_type_name, of)
    @test got == Dict("$_HE_VEC&" => (7, "Ptr{_RB_AT_7{true}}"), "const $_HE_VEC&" => (7, "Ptr{_RB_AT_7{false}}"),
                      "$_HE_VEC*" => (7, "Ptr{_RB_AT_7{true}}"), "const $_HE_VEC*" => (7, "Ptr{_RB_AT_7{false}}"))
    # One the module has a type for is a pointer to that, as it was.
    @test isempty(_HE_W._returned_container_pointers(fns, Set([_HE_W._sanitize_cpp_type_name(_HE_VEC)]), _HE_W._sanitize_cpp_type_name, of))
end

# ── The runtime ──────────────────────────────────────────────────────────────

# An "array" is a pointer and a count in 24 bytes; every change gives it new memory and
# poisons the old, which is what a view that kept an address would read.
struct _HEFake; data::Ptr{Cint}; n::Csize_t; pad::Csize_t; end
const _HE_ASKED = Ref(0)
const _HE_OLD = Ptr{Cint}[]
_he_data(o::Ptr{Cvoid}, level::Csize_t, out::Ptr{_HE_A.In})::Cint =
    (_HE_ASKED[] += 1; f = unsafe_load(Ptr{_HEFake}(o)); unsafe_store!(out, _HE_A.In(f.data, f.n)); Cint(0))
function _he_set!(p::Ptr{Cvoid}, v::Vector{Cint}; first = false)
    first || (f = unsafe_load(Ptr{_HEFake}(p)); foreach(i -> unsafe_store!(f.data, -1, i), 1:Int(f.n)); push!(_HE_OLD, f.data))
    q = Ptr{Cint}(Libc.malloc(4 * max(length(v), 1)))
    foreach(i -> unsafe_store!(q, v[i], i), eachindex(v))
    unsafe_store!(Ptr{_HEFake}(p), _HEFake(q, length(v), 0))
end
_he_make(d::Ptr{Cvoid}, p::Ptr{Cvoid}, n::Csize_t)::Cint = (_he_set!(d, Cint[unsafe_load(Ptr{Cint}(p), i) for i in 1:n]; first = true); Cint(0))
const _HE_ENDED = Ref(0)
_he_end(::Ptr{Cvoid})::Cvoid = (_HE_ENDED[] += 1; nothing)
_he_copy(d::Ptr{Cvoid}, s::Ptr{Cvoid})::Cint = (unsafe_store!(Ptr{_HEFake}(d), unsafe_load(Ptr{_HEFake}(s))); Cint(0))
function _he_kind(size = 24)
    k = _HE_O.Kind("vector<int>", size, 8, true, true, true, "e", "c", "m")
    k.ender = @cfunction(_he_end, Cvoid, (Ptr{Cvoid},))
    k.copier = k.mover = @cfunction(_he_copy, Cint, (Ptr{Cvoid}, Ptr{Cvoid}))
    k.process = _HE_O._PROCESS[]
    return k
end
function _he_array()
    s = _HE_A.Shape(_he_kind(), 1, 1, Int[], false, 4, "make", "data", "lib")
    s.maker = @cfunction(_he_make, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Csize_t))
    s.reader = @cfunction(_he_data, Cint, (Ptr{Cvoid}, Csize_t, Ptr{_HE_A.In}))
    s.process = _HE_O._PROCESS[]
    return _HE_E.holds!(s, Vector{Cint})
end
const _HE_S = _he_array()
const _HE_B = NTuple{24,UInt8}
_he_int(v) = _HE_E.lasting(Vector{Cint}, _HE_B, _HE_S, v)
_he_change!(o, v) = GC.@preserve o _he_set!(Ptr{Cvoid}(pointer_from_objref(o)), v)

struct _HEAt{W} <: _HE_E.At{W} end
_HE_E.contents(::Type{<:_HEAt}) = _HE_E.Contents{Vector{Cint}}(_HE_S)

@testset "a view of an array" begin
    o = _he_int([1, 2, 3])
    v = RepliBuild.elements(o)
    @test v isa AbstractVector{Cint} && v == [1, 2, 3] && RepliBuild.elements(v) === v
    _he_change!(o, Cint[9, 8])
    @test (length(v), v[1], collect(v), sum(v)) == (2, 9, Cint[9, 8], 17)
    @test_throws BoundsError v[3]
    @test_throws BoundsError v[0]
    @test_throws BoundsError (v[3] = 1)
    # A loop whose body shortens it stops; one whose body lengthens it goes on.
    n = 0
    for _ in v
        (n += 1) == 1 && _he_change!(o, Cint[9])
    end
    @test n == 1
    n = 0
    for _ in v
        (n += 1) == 1 && _he_change!(o, Cint[1, 2, 3])
    end
    @test n == 3
    v[2] = 0x05
    @test collect(RepliBuild.elements(o)) == [1, 5, 3]
    @test_throws InexactError (v[1] = 2^40)
    before = _HE_ASKED[]
    v[1], v[2]
    @test _HE_ASKED[] == before + 2                                     # asked each time
    # Through a pointer: written where C++ lets one.
    GC.@preserve o begin
        p = pointer_from_objref(o)
        rw, ro = RepliBuild.elements(Ptr{_HEAt{true}}(p)), RepliBuild.elements(Ptr{_HEAt{false}}(p))
        rw[1] = 4
        @test ro[1] == 4
        @test_throws "gave it as `const`" (ro[1] = 5)
    end
    # Passed on, it is a vector of elements.
    @test _HE_A._elements(v) && !_HE_A.is_object(v)
    # The owner is asked whether it is still there, and lives while the view does.
    RepliBuild.release!(o)
    @test_throws "was released" v[1]
    @test_throws "was released" length(v)
    @test_throws "was released" RepliBuild.elements(o)
    @test occursin("no longer readable", summary(v))
end

@testset "one that lasts" begin
    ended = _HE_ENDED[]
    x = _he_int(i for i in 1:3)
    @test x isa _HE_O.Owned{_HE_B} && collect(RepliBuild.elements(x)) == 1:3
    @test isempty(RepliBuild.elements(_he_int(())))
    # By reference and by pointer it is itself, and the call ends nothing of it.
    P = Ptr{RepliBuild.JITManager.Opaque}
    a = _HE_A.array_inout(Vector{Cint}, _HE_B, _HE_S, P, x)
    @test a.ptr == pointer_from_objref(x) && a.temp === nothing && a.target === nothing
    b = _HE_A.array_arg(Vector{Cint}, _HE_B, _HE_S, P, false, x)
    @test b.ptr == pointer_from_objref(x) && b.temp === nothing
    _HE_A.settle!(a); _HE_O.settle!(b)
    @test RepliBuild.isalive(x) && _HE_ENDED[] == ended
    # By value C++'s copy of it.
    c = _HE_A.array_arg(Vector{Cint}, _HE_B, _HE_S, RepliBuild.JITManager.ByValue{_HE_B}, true, x)
    @test c.ptr != pointer_from_objref(x) && c.temp !== nothing
    _HE_O.settle!(c)
    @test _HE_ENDED[] == ended + 1 && RepliBuild.isalive(x)
    RepliBuild.release!(x); RepliBuild.release!(x)
    @test _HE_ENDED[] == ended + 2
    @test_throws ArgumentError _he_int(3)
    @test_throws ArgumentError _he_int("abc")
    # One held as another type of its bytes is of the same C++ type.
    struct_held = _HE_O.born!(_HE_O.slot(NTuple{3,UInt64}, _HE_S.kind, "lib"))
    _he_set!(Ptr{Cvoid}(pointer_from_objref(struct_held)), Cint[1]; first = true)
    @test _HE_O.byvalue(_HE_B, _HE_S.kind, "lib", struct_held).temp !== nothing
end

# A "map" from int to array: a word that names an entry of `_HE_MAPS`, whose nodes are 40
# bytes each (the key, then the array at 8), which stay where they are.
const _HE_MAPS = Dict{Int,Vector{Pair{Cint,Vector{UInt64}}}}()
_he_nodes(o) = _HE_MAPS[unsafe_load(Ptr{Int}(o))]
_he_node(k, v) = (n = zeros(UInt64, 5); unsafe_store!(Ptr{Cint}(pointer(n)), Cint(k));
                  GC.@preserve n _he_set!(Ptr{Cvoid}(pointer(n) + 8), Cint.(v); first = true); Cint(k) => n)
function _he_where(o::Ptr{Cvoid}, out::Ptr{UInt}, cap::Csize_t)::Clonglong
    at = 0
    for (_, n) in _he_nodes(o), w in (UInt(pointer(n)), UInt(pointer(n)) + 8)
        (at += 1) <= cap && unsafe_store!(out, w, at)
    end
    return length(_he_nodes(o))
end
_he_count(o::Ptr{Cvoid}, out::Ptr{_HE_A.In})::Cint = (unsafe_store!(out, _HE_A.In(C_NULL, length(_he_nodes(o)))); Cint(2))
function _he_find(o::Ptr{Cvoid}, c::Ptr{_HE_C.Column}, out::Ptr{UInt}, cap::Csize_t)::Clonglong
    want = unsafe_load(Ptr{Cint}(unsafe_load(c).p))
    for (k, n) in _he_nodes(o)
        k == want || continue
        unsafe_store!(out, UInt(pointer(n)), 1); unsafe_store!(out, UInt(pointer(n)) + 8, 2)
        return 1
    end
    return 0
end
function _he_map(id, entries; form = :map, find = true)
    _HE_MAPS[id] = [_he_node(k, v) for (k, v) in entries]
    k = _he_kind(8)
    s = _HE_C.Shape(k, 2, form, (_HE_C.Plain(4), _HE_S), "w", "m", "a", "lib", "d", find ? "f" : "", false, false)
    s.finder = @cfunction(_he_where, Clonglong, (Ptr{Cvoid}, Ptr{UInt}, Csize_t))
    s.counter = @cfunction(_he_count, Cint, (Ptr{Cvoid}, Ptr{_HE_A.In}))
    s.lookup = find ? @cfunction(_he_find, Clonglong, (Ptr{Cvoid}, Ptr{_HE_C.Column}, Ptr{UInt}, Csize_t)) : C_NULL
    s.process = _HE_O._PROCESS[]
    _HE_E.holds!(s, form === :map ? Dict{Cint,Vector{Cint}} : Vector{Pair{Cint,Vector{Cint}}})
    o = _HE_O.slot(NTuple{8,UInt8}, k, "lib")
    GC.@preserve o unsafe_store!(Ptr{Int}(pointer_from_objref(o)), id)
    return _HE_O.born!(o)
end

@testset "a view of a map" begin
    m = RepliBuild.elements(_he_map(1, [1 => [10, 11], 2 => [20]]))
    @test m isa AbstractDict && length(m) == 2 && collect(keys(m)) == [1, 2] && Dict(k => collect(v) for (k, v) in m) == Dict(1 => [10, 11], 2 => [20])
    @test (haskey(m, 1), haskey(m, 3), haskey(m, 2^40), get(m, 3, :none)) == (true, false, false, :none)
    @test_throws KeyError m[3]
    @test_throws MethodError m["x"]
    @testset "what the library took out" begin
        (a, b, c) = (m[1], m[2], last(first(m)))
        node = _HE_MAPS[1][1]                                  # (kept, so that its memory is not another's)
        popfirst!(_HE_MAPS[1])
        @test collect(b) == [20] && length(m) == 1
        @test_throws "no longer in its C++" a[1]
        @test_throws "no longer in its C++" collect(c)
        pushfirst!(_HE_MAPS[1], _he_node(1, [7]))              # another with the key is what the key finds
        @test collect(a) == [7]
    end
    # Where the type finds nothing by a key, nothing here pretends to.
    n = RepliBuild.elements(_he_map(2, [1 => [10], 2 => [20, 21]]; find = false))
    @test_throws "no `find(key)`" n[1]
    @test_throws "no `find(key)`" haskey(n, 1)
    inner = [v for (_, v) in n]
    popfirst!(_HE_MAPS[2])
    @test collect(inner[2]) == [20, 21]                          # found by where it is
    @test_throws "no longer in its C++" inner[1][1]
    s = RepliBuild.elements(_he_map(3, [1 => [1], 1 => [2]]; form = :multimap))
    @test !(s isa AbstractDict) && length(s) == 2 && [k => collect(v) for (k, v) in s] == [1 => [1], 1 => [2]]
end

struct _HERecord; id::Clong; numbers::NTuple{24,UInt8}; level::NTuple{8,UInt8}; end
const _HE_LEVEL = _HE_C.Shape(_he_kind(8), 2, :optional, (_HE_C.Plain(4),), "w", "m", "a", "lib")
_HE_O.members(::Type{_HERecord}) =
    (numbers = (8, _HE_M.ReadOnly(_HE_M.Elements{Vector{Cint}}(_HE_S, _HE_M.Routine("s", "lib")), "C++ declares it `const`")),
     level = (32, _HE_M.Container{_HE_C.Opt{Cint}}(_HE_LEVEL)))

@testset "a member, and what is none" begin
    k = _he_kind(sizeof(_HERecord))
    o = _HE_O.born!(_HE_O.slot(_HERecord, k, "lib"))
    GC.@preserve o _he_set!(Ptr{Cvoid}(pointer_from_objref(o)) + 8, Cint[5, 6]; first = true)
    v = RepliBuild.elements(o, :numbers)
    @test collect(v) == [5, 6]
    @test_throws "C++ declares it `const`" (v[1] = 1)
    @test_throws "no elements" RepliBuild.elements(o, :id)
    @test_throws "has no field" RepliBuild.elements(o, :nothing_of_that_name)
    @test_throws "has no elements to visit" RepliBuild.elements(o, :level)
    @test_throws "elements(x, :name)" RepliBuild.elements(o)
    @test_throws "does not say what it points at" RepliBuild.elements(Ptr{Cvoid}(8))
    @test_throws "elements(p, :name)" RepliBuild.elements(Ptr{_HERecord}(8))
    @test_throws "null" RepliBuild.elements(Ptr{_HERecord}(0), :numbers)
    @test_throws "no C++ container" RepliBuild.elements([1, 2])
    @test_throws ArgumentError RepliBuild.elements(o[], :numbers)            # a copy of the bytes is not the object
end
