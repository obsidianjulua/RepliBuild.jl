include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()

const RB = M.RepliBuild                 # what `using RepliBuild` gives a user
const S = "std::shared_ptr<SNode>"
const SRef = M.shared_ptr_SNode
asptr(r::Base.RefValue) = Ptr{SRef}(Base.unsafe_convert(Ptr{Cvoid}, r))

case(S, "make") do
    nomake(r"^[a-z]+_(std_)?shared_ptr", "the library's `sp_make` is the way")
end
case(S, "return by value") do
    r = M.sp_make(5)
    v = GC.@preserve r unsafe_load(RB.pointee(r)).v
    works(v, 5, "the C++ object, a $(describe(r)), held where C++ built it; `RepliBuild.pointee(r)` is the object it owns, a $(describe(RB.pointee(r)))")
end
case(S, "pass by reference") do
    r = M.sp_make(5)
    works((M.sp_read(r), M.sp_read(Ref(r))), (5, 5), "the object, and Ref(r) as the manual said while a container was its bytes")
end
case(S, "pass by reference") do
    r = Ref(M.sp_make(5))
    GC.@preserve r works((M.sp_read(asptr(r)), M.sp_count(asptr(r)), unsafe_load(M.sp_raw(asptr(r))).v), (5, 1, 5), "a hand-made Ptr{shared_ptr_SNode} to the object")
end
case(S, "pass by value") do
    r = M.sp_make(5)
    works((M.sp_take(r), M.sp_take(r), RB.isalive(r)), (5, 5, true), "the object, passed twice: C++ copies it, and the caller keeps its own")
end
case(S, "use count after a by-value pass") do
    # C++ copies a shared_ptr into a by-value parameter and ends the copy when
    # the call returns: the count is 1 again.
    r = M.sp_make(5)
    M.sp_take(r); M.sp_take(r)
    works(M.sp_count(r), 1)
end
case(S, "copied and ended by Julia") do
    # `copy` is the shared_ptr's own copy constructor, and ending a copy is its
    # destructor: the library's use count follows both.
    r = M.sp_make(5)
    c = copy(r)
    two = M.sp_count(r)
    RB.release!(c)
    one = M.sp_count(r)
    (() -> (copy(r); copy(r); nothing))()
    GC.gc(); GC.gc()
    works((two, one, M.sp_count(r)), (2, 1, 1), "copy(r) is a second owner; release!, or a collection, ends it")
end

const W = "std::weak_ptr<SNode>"
case(W, "return by value") do
    r = M.sp_make(5)
    w = M.wp_of(r)
    works((M.wp_alive(w), w._M_ptr != C_NULL), (1, true), "the C++ object, a $(describe(w)); the object pointer reads as a field")
end
case(W, "pass by reference") do
    r = M.sp_make(5)
    w = M.wp_of(r)
    works((M.wp_alive(w), M.wp_alive(Ref(w))), (1, 1), "the returned object, and Ref of it")
end
case(S, "pass where the object is taken") do
    r = M.sp_make(5)
    works(M.sn_value(r), 5, "the shared_ptr itself, at a const SNode*")
end
case(S, "pass where the object is taken by reference") do
    # The manual ("What a pointer argument accepts") takes it there too.
    r = M.sp_make(5)
    works(M.sn_value_ref(r), 5, "the shared_ptr itself, at a const SNode&")
end
case(S, "pass where the object is taken by reference") do
    r = M.sp_make(5)
    GC.@preserve r works(M.sn_value_ref(RB.pointee(r)), 5, "`RepliBuild.pointee(r)`, at a const SNode&")
end
case(S, "an empty one") do
    r = M.sp_none()
    e = try M.sn_value(r); nothing catch err; err end
    works((M.sp_read(r), e isa ArgumentError), (-1, true), "passes as a shared_ptr, and is an ArgumentError where the object is wanted")
end

const V = "std::vector<std::shared_ptr<SNode>>"
case(V, "return by value") do
    v = M.spv_make(3)
    works(([M.sp_read(p) for p in v], M.sp_count(v[1])), (Cint[0, 1, 2], 1), "a Vector of shared_ptrs, each a second owner until the C++ vector is gone")
end
case(V, "pass by reference") do
    a = M.sp_make(5); b = M.sp_make(6)
    works((M.spv_total([a, b]), M.sp_count(a)), (11, 1), "a Vector of the objects the library returned; the caller keeps its own")
end

const P = "std::shared_ptr<SShape> (a class with virtual functions)"
case(P, "make") do
    works(M.sps_sides(M.ManagedSShape(sides = () -> 3)), 3, "`M.ManagedSShape(sides = f)`, implemented in Julia, given to a by-value shared_ptr")
end
case(P, "pass by reference") do
    s = RB.shared(M.ManagedSShape(sides = () -> 4))
    works((M.sps_sides_ref(s), M.sps_sides(s), M.sps_sides_ref(s)), (4, 4, 4), "`RepliBuild.shared(object)`, passed by reference and by value")
end
done()
