# Subprocess probe for test_implicit_ctor_live.jl: objects of the classes of
# ic.h whose source declares no constructor, made from Julia, and virtual calls
# on zeroed records. Prints one "PROBE <case>: PASS|FAIL …" line each, then
# PROBE_DONE. Run: julia --project=<RepliBuild> probe.jl <wrapper_path>

using RepliBuild

const M = include(ARGS[1])

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE $name: ", verdict)
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")
function refused(p, what, f, says)
    r = try f() catch e; e end
    (r isa ArgumentError && all(s -> occursin(s, r.msg), says)) || push!(p, "$what: got $(first(repr(r), 200))")
end

probe("a_class_that_cannot_be_copied") do p
    before = M.ic_live()
    l = M.ManagedLock()
    check(p, "constructed once", M.ic_live() - before, 1)
    check(p, "a member's initializer", M.ic_Lock_tries(l), 3)
    check(p, "first try_lock", M.ic_Lock_try_lock(l), true)
    check(p, "second try_lock", M.ic_Lock_try_lock(l), false)
    check(p, "the object's own state", M.ic_Lock_tries(l), 2)
    M.ic_Lock_unlock(l)
    RepliBuild.release!(l)
    check(p, "ended once", M.ic_live() - before, 0)
end

probe("a_virtual_destructor_alone") do p
    check(p, "size of \"fresh\"", M.ic_Named_size(M.ManagedNamed()), 5)
end

probe("a_class_with_virtual_functions") do p
    c = M.ManagedClip()
    M.ic_Clip_add(c, 4)
    M.ic_Clip_add(c, 5)
    check(p, "execute", M.ic_Clip_execute(c), 18)
    check(p, "text", M.ic_Clip_text(c, "n="), "n=18")
    check(p, "run", M.ic_Clip_run(c), 19)
end

probe("a_class_delete_through_a_pointer_may_be_wrong_for") do p
    check(p, "made", M.ic_turned(M.ManagedKnob()), 4)
    check(p, "implemented", M.ic_turned(M.ManagedKnob(turn = () -> 9)), 9)
    r = try M.ManagedKnob(Ptr{M.Knob}(16)) catch e; e end
    check(p, "a raw pointer is not taken", r isa ErrorException, true)
end

probe("an_aggregate_that_owns_memory") do p
    check(p, "weigh", M.ic_weigh(M.ManagedOptions()), 37)
    check(p, "box_size", M.ic_box_size(M.ManagedBox_int()), 5)
end

probe("what_cpp_does_not_make") do p
    check(p, "plain data has no owning type", isdefined(M, :ManagedPlain), false)
    check(p, "plain data is a Julia value", M.ic_plain_sum(Ref(M.Plain(3, 4))), 7)
    check(p, "a reference member", isdefined(M, :ManagedBound), false)
    check(p, "a class that declares another constructor", M.ic_Fixed_get(M.ManagedFixed(6)), 6)
    r = try M.ManagedFixed() catch e; e end
    check(p, "...has no default one", r isa MethodError, true)
end

probe("a_virtual_call_on_a_zeroed_record") do p
    z = Ref(M.Clip())
    refused(p, "execute", () -> M.ic_Clip_execute(z), ("ic::Clip::execute() const", "ManagedClip("))
    refused(p, "text", () -> M.ic_Clip_text(z, "n="), ("ic::Clip::text(", "ManagedClip("))
    refused(p, "destroy", () -> M.ic_Clip_destroy_Clip(z), ("~Clip()", "vtable"))
    mem = zeros(UInt8, M.struct_size(:Clip))
    GC.@preserve mem refused(p, "a raw pointer", () -> M.ic_Clip_execute(Ptr{M.Clip}(pointer(mem))), ("vtable",))
    refused(p, "null", () -> M.ic_Clip_execute(Ptr{M.Clip}(C_NULL)), ("null pointer",))
    check(p, "delete of null does nothing", M.ic_Clip_delete_Clip(Ptr{M.Clip}(C_NULL)), nothing)
end

probe("a_record_a_constructor_ran_on") do p
    z = Ref(M.Clip())
    M.ic_Clip_Clip(z)
    M.ic_Clip_add(z, 7)
    check(p, "execute", M.ic_Clip_execute(z), 14)
    M.ic_Clip_destroy_Clip(z)
    s = M.ManagedShape(sides = () -> 4)
    check(p, "an object Julia implements", (M.ic_Shape_sides(s), M.ic_Shape_twice(s)), (4, 8))
end

println("PROBE_DONE")
