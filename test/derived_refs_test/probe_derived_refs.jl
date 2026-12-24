# Subprocess probe for test_derived_refs_live.jl: functions taking a reference
# to a base class, called through the wrapper of derived_refs_test with each
# kind of object a caller holds for a derived class. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE. Circle answers
# 100 + r, Square 200 + side, Gizmo 300 + v; `count_of` reads an Item's second
# base, 32 bytes in, so a right count says the address was moved there.
# Run: julia --project=<RepliBuild> probe_derived_refs.jl <wrapper_path>

using RepliBuild

wrapper, = ARGS
const M = include(wrapper)

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $name: ", verdict)
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")
function refused(p, what, E, f; says = nothing)
    try
        r = f()
        push!(p, "$what: not refused, gave $(repr(r))")
    catch e
        e isa E || return push!(p, "$what: $(typeof(e)), want $E: " * first(sprint(showerror, e), 200))
        says === nothing || occursin(says, sprint(showerror, e)) ||
            push!(p, "$what: the message does not name $(repr(says)): " * first(sprint(showerror, e), 300))
    end
    return nothing
end

# Called from compiled functions, as a caller's code is.
read_id(x) = M.dr_read_id(x)
read_id_fast(x) = M.dr_read_id_fast(x)
count_of(x) = M.dr_count_of(x)
count_of_fast(x) = M.dr_count_of_fast(x)

probe("a_typed_pointer_to_a_derived_class") do p
    c = M.dr_make_circle(3)
    check(p, "typeof(make_circle(3))", typeof(c), Ptr{M.Circle})
    check(p, "read_id(Ptr{Circle})", read_id(c), Cint(103))
    check(p, "read_id(Ptr{Square})", read_id(M.dr_make_square(4)), Cint(204))
    check(p, "read_id(Ptr{Shape})", read_id(M.dr_make_shape(6)), Cint(106))
    check(p, "read_id(Ptr{Cvoid})", read_id(Ptr{Cvoid}(c)), Cint(103))
end

probe("a_ref_of_a_derived_struct") do p
    r = Ref(unsafe_load(M.dr_make_circle(5)))
    check(p, "read_id(Ref(Circle))", read_id(r), Cint(105))
end

probe("a_managed_derived_object") do p
    m = M.ManagedCircle(7)
    check(p, "read_id(ManagedCircle(7))", read_id(m), Cint(107))
    check(p, "read_id_fast(ManagedCircle(7))", read_id_fast(m), Cint(107))
    RepliBuild.release!(m)
    refused(p, "read_id(released)", Exception, () -> read_id(m))
end

probe("a_factory_object") do p
    g = M.Gizmo(Cint(2))
    check(p, "read_id(Gizmo(2))", read_id(g), Cint(302))
    check(p, "read_id_fast(Gizmo(2))", read_id_fast(g), Cint(302))
end

probe("a_held_smart_pointer") do p
    s = M.dr_share_circle(8)
    check(p, "share_circle isa Owned", s isa RepliBuild.CxxObjects.Owned, true)
    check(p, "read_id(share_circle(8))", read_id(s), Cint(108))
    check(p, "read_id_fast(share_circle(8))", read_id_fast(s), Cint(108))
end

probe("the_plain_call") do p
    c = M.dr_make_circle(9)
    check(p, "read_id_fast(Ptr{Circle})", read_id_fast(c), Cint(109))
    check(p, "read_id_fast(Ref(Circle))", read_id_fast(Ref(unsafe_load(c))), Cint(109))
    check(p, "read_id_fast(Ptr{Shape})", read_id_fast(M.dr_make_shape(2)), Cint(102))
    i = M.dr_new_item(4)
    check(p, "count_of_fast(Ptr{Item})", count_of_fast(i), Cint(4))
    check(p, "count_of_fast(Ref(Counted))", count_of_fast(Ref(unsafe_load(M.Item_as_Counted(i)))), Cint(4))
end

probe("a_reference_that_is_not_const") do p
    c = M.dr_make_circle(1)
    M.dr_set_tag(c, 9)
    check(p, "get_tag after set_tag(Ptr{Circle})", M.dr_get_tag(c), Cint(9))
    m = M.ManagedSquare(1)
    M.dr_set_tag(m, 4)
    check(p, "get_tag after set_tag(ManagedSquare)", M.dr_get_tag(m), Cint(4))
end

@noinline function held_item_calls(p)
    it = M.dr_make_item(6)
    check(p, "make_item isa Owned", it isa RepliBuild.CxxObjects.Owned, true)
    check(p, "count_of(make_item(6))", count_of(it), Cint(6))
    check(p, "count_of_fast(make_item(6))", count_of_fast(it), Cint(6))
    check(p, "count_of(Ref(make_item(6)))", count_of(Ref(it)), Cint(6))
    return nothing
end

probe("a_second_base_at_its_offset") do p
    check(p, "count_of(new_item(5))", count_of(M.dr_new_item(5)), Cint(5))
    check(p, "count_of_fast(new_item(5))", count_of_fast(M.dr_new_item(5)), Cint(5))
    held_item_calls(p)
    m = M.ManagedItem()
    check(p, "count_of(ManagedItem())", count_of(m), Cint(0))
end

@noinline function upcast_held(p)
    it = M.dr_make_item(3)
    up = M.Item_as_Counted(it)
    check(p, "typeof(Item_as_Counted(held))", typeof(up), Ptr{M.Counted})
    check(p, "count_of(Item_as_Counted(make_item(3)))", GC.@preserve(it, count_of(M.Item_as_Counted(it))), Cint(3))
    check(p, "Item_as_Counted(Ref(held))", GC.@preserve(it, count_of(M.Item_as_Counted(Ref(it)))), Cint(3))
    return nothing
end

probe("the_upcast_helper") do p
    upcast_held(p)
    q = M.dr_new_item(4)
    check(p, "count_of(Item_as_Counted(Ptr{Item}))", count_of(M.Item_as_Counted(q)), Cint(4))
    check(p, "Item_as_Counted(Ptr{Cvoid}) is the pointer moved", M.Item_as_Counted(Ptr{Cvoid}(q)), Ptr{M.Counted}(Ptr{Cvoid}(q) + 32))
    m = M.ManagedItem()
    check(p, "Item_as_Counted(ManagedItem)", GC.@preserve(m, count_of(M.Item_as_Counted(m))), Cint(0))
    l = M.dr_make_left()
    check(p, "vvalue(Left_as_VBase(make_left()))", M.dr_vvalue(M.Left_as_VBase(l)), Cint(9))
    ml = M.ManagedLeft()
    check(p, "vvalue(Left_as_VBase(ManagedLeft()))", GC.@preserve(ml, M.dr_vvalue(M.Left_as_VBase(ml))), Cint(7))
end

probe("an_overload_set_on_the_reference") do p
    check(p, "kind(Ptr{Circle})", M.dr_kind(M.dr_make_circle(1)), Cint(1))
    check(p, "kind(Gizmo)", M.dr_kind(M.Gizmo(Cint(1))), Cint(1))
    check(p, "kind(Ptr{Item})", M.dr_kind(M.dr_new_item(1)), Cint(2))
    check(p, "kind(make_item(1))", M.dr_kind(M.dr_make_item(1)), Cint(2))
    refused(p, "kind(Ptr{Both})", MethodError, () -> M.dr_kind(M.dr_make_both()))
    refused(p, "kind(Ptr{Unrelated})", MethodError, () -> M.dr_kind(M.dr_make_unrelated()))
    # a reference beside a pointer to a derived class keeps what it took
    check(p, "touch(Ptr{Circle})", M.dr_touch(M.dr_make_circle(1)), Cint(20))
    check(p, "touch(Ptr{Shape})", M.dr_touch(M.dr_make_shape(1)), Cint(10))
    check(p, "touch(ManagedCircle)", M.dr_touch(M.ManagedCircle(1)), Cint(20))
    check(p, "touch(ManagedShape)", M.dr_touch(M.ManagedShape(id = () -> 5)), Cint(10))
    check(p, "read_id_fast(ManagedShape)", read_id_fast(M.ManagedShape(id = () -> 5)), Cint(5))
end

probe("a_virtual_base_is_the_helpers") do p
    l = M.dr_make_left()
    refused(p, "vvalue(Ptr{Left})", ArgumentError, () -> M.dr_vvalue(l); says = "Left_as_VBase")
    check(p, "vvalue(Ptr{VBase})", M.dr_vvalue(M.Left_as_VBase(l)), Cint(9))
end

probe("an_ambiguous_base_is_refused") do p
    refused(p, "count_of(Ptr{Both})", ArgumentError, () -> count_of(M.dr_make_both()); says = "more than one")
    check(p, "count_of(Both_as_RightCount)", count_of(M.Both_as_RightCount(M.dr_make_both())), Cint(0))
end

probe("an_unrelated_object_is_refused") do p
    u = M.dr_make_unrelated()
    refused(p, "read_id(Ptr{Unrelated})", MethodError, () -> read_id(u))
    refused(p, "read_id_fast(Ptr{Unrelated})", MethodError, () -> read_id_fast(u))
    refused(p, "read_id(Ref(Unrelated))", MethodError, () -> read_id(Ref(unsafe_load(u))))
    refused(p, "read_id(Ref(1))", MethodError, () -> read_id(Ref(1)))
    refused(p, "read_id(held Item)", MethodError, () -> read_id(M.dr_make_item(1)))
    refused(p, "read_id(a Circle value)", MethodError, () -> read_id(unsafe_load(M.dr_make_circle(1))))
    refused(p, "count_of(Ptr{Circle})", MethodError, () -> count_of(M.dr_make_circle(1)))
    refused(p, "count_of_fast(ManagedCircle)", MethodError, () -> count_of_fast(M.ManagedCircle(1)))
end

println("PROBE_DONE")
