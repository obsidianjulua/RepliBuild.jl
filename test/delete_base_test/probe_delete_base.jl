# Subprocess probe for test_delete_base_live.jl: ends objects held as pointers
# to a base class every way the wrapper has, and reads the library's log of
# the destructors that ran. Calling an abstract class's own destructor kills
# the process, which is why this is a child. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_delete_base.jl <wrapper_path>

wrapper, = ARGS
using RepliBuild
const M = include(wrapper)
const release! = RepliBuild.release!

function probe(f, name)
    M.db_take_log()
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(first(p, 4), "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $name: ", verdict)
    flush(stdout)
end
# The log `f` leaves is `want`, and no Part outlives it.
function ends(f, p, what, want)
    M.db_take_log()
    parts = M.db_parts()
    x = f()
    got = M.db_take_log()
    got == want || push!(p, "$what: $(repr(got)), C++ gives $(repr(want))")
    M.db_parts() == parts || push!(p, "$what: $(M.db_parts() - parts) part(s) left")
    return x
end

probe("abstract_base") do p
    want = "~FileStore ~Part ~Store free"
    ends(() -> M.db_Store_delete_Store(M.db_open_store()), p, "delete", want)
    ends(() -> release!(M.ManagedStore(M.db_open_store())), p, "release!", want)
    ends(p, "destroy", "~FileStore ~Part ~Store") do
        s = M.db_open_store()
        M.db_Store_destroy_Store(s)
        M.db_give_back(s)
    end
end

probe("base_that_is_not_abstract") do p
    want = "~Big ~Part ~Node free"
    ends(() -> M.db_Node_delete_Node(M.db_open_node()), p, "delete", want)
    ends(() -> release!(M.ManagedNode(M.db_open_node())), p, "release!", want)
    ends(() -> release!(M.c_open_node_safe()), p, "_safe", want)
    ends(p, "destroy", "~Big ~Part ~Node") do
        n = M.db_open_node()
        M.db_Node_destroy_Node(n)
        M.db_give_back(n)
    end
    # An object that is exactly a Node: as before.
    ends(() -> M.db_Node_delete_Node(M.db_plain_node()), p, "delete a Node", "~Node free")
    ends(() -> release!(M.ManagedNode(M.db_plain_node())), p, "release! a Node", "~Node free")
end

probe("made_with_new") do p
    ends(p, "Managed(args)", "~Node free") do
        n = M.ManagedNode(5)
        M.db_Node_id(n) == 5 || push!(p, "id $(M.db_Node_id(n))")
        release!(n)
        release!(n)                      # ended once
    end
    # In the caller's own memory: destroyed there, never freed.
    ends(p, "constructed in place", "~Node") do
        buf = zeros(UInt8, 64)
        GC.@preserve buf begin
            q = Ptr{Cvoid}(pointer(buf))
            M.db_Node_Node(q, 6)
            M.db_Node_destroy_Node(q)
        end
    end
end

probe("second_base_and_virtual_base") do p
    ends(() -> M.db_Right_delete_Right(M.db_open_right()), p, "Right delete", "~Both ~Part ~Right ~Left")
    ends(() -> release!(M.ManagedRight(M.db_open_right())), p, "Right release!", "~Both ~Part ~Right ~Left")
    ends(() -> M.db_Top_delete_Top(M.db_open_top()), p, "Top delete", "~Bottom ~Part ~Top")
    ends(() -> release!(M.ManagedTop(M.db_open_top())), p, "Top release!", "~Bottom ~Part ~Top")
end

probe("protected_destructor") do p
    want = "~SharedBig ~Part ~Shared free"
    ends(() -> M.db_Shared_delete_Shared(M.db_open_shared()), p, "delete", want)
    ends(() -> release!(M.ManagedShared(M.db_open_shared())), p, "release!", want)
    want = "~HeldBig ~Part ~Held free"
    ends(() -> M.db_Held_delete_Held(M.db_open_held()), p, "abstract delete", want)
    ends(() -> release!(M.ManagedHeld(M.db_open_held())), p, "abstract release!", want)
end

probe("private_destructor_as_before") do p
    ends(() -> M.db_Locked_shut(M.db_Locked_open()), p, "the class's own function", "~Locked free")
    ends(() -> M.db_Locked_delete_Locked(M.db_Locked_open()), p, "delete", "~Locked free")
    ends(() -> release!(M.ManagedLocked(M.db_Locked_open())), p, "release!", "~Locked free")
end

probe("the_librarys_own_deleter_wins") do p
    want = "destroy_handle ~FileHandle ~Part ~Handle free"
    ends(() -> release!(M.ManagedHandle(M.db_open_handle())), p, "release!", want)
    ends(() -> M.db_Handle_delete_Handle(M.db_open_handle()), p, "delete", "~FileHandle ~Part ~Handle free")
end

probe("destructor_not_virtual_as_before") do p
    ends(() -> release!(M.ManagedLoose(8)), p, "release!", "~Loose free")
    ends(p, "destroy", "~Loose") do
        l = M.db_open_loose()
        M.db_Loose_destroy_Loose(l)
        M.db_give_back(l)
    end
    isdefined(M, :db_Loose_delete_Loose) && push!(p, "db_Loose_delete_Loose is defined")
end

probe("factory_struct") do p
    ends(p, "finalize", "~Rect free") do
        r = M.Rect(2.0, 3.0)
        M.db_Rect_area(r) == 6.0 || push!(p, "area $(M.db_Rect_area(r))")
        finalize(r)
    end
end

probe("implemented_in_julia") do p
    ends(p, "release!", "~Store free") do
        s = M.ManagedStore(size = () -> 7)
        M.db_store_size(s) == 7 || push!(p, "size $(M.db_store_size(s))")
        release!(s)
    end
    # Deleted by its address, it is still ended as the class it is.
    ends(p, "delete by address", "~Node free") do
        n = M.ManagedNode(4; id = () -> 9)
        M.db_Node_id(M.db_cpp_same(n)) == 9 || push!(p, "id $(M.db_Node_id(n))")
        M.db_Node_delete_Node(RepliBuild.disown!(n))
    end
end

probe("a_class_no_header_defines") do p
    ends(() -> M.db_Hidden_delete_Hidden(M.db_open_hidden()), p, "delete", "~Hidden free")
    h = M.db_open_hidden_abs()
    for f in (M.db_HiddenAbs_delete_HiddenAbs, M.db_HiddenAbs_destroy_HiddenAbs)
        msg = try f(h); "no error" catch e; sprint(showerror, e) end
        occursin("abstract class", msg) || push!(p, "$f: $(first(msg, 120))")
    end
    ends(() -> M.db_drop_hidden_abs(h), p, "the library's own", "~HiddenAbs free")
    isdefined(M, :ManagedHiddenAbs) && push!(p, "ManagedHiddenAbs is defined")
end

# Objects held only as base pointers, ended by the collector, on whatever
# thread and at whatever moment it runs.
@noinline function litter(n)
    for i in 1:n
        M.ManagedStore(M.db_open_store())
        M.c_open_node_safe()
        M.ManagedRight(M.db_open_right())
        M.ManagedTop(M.db_open_top())
        M.ManagedShared(M.db_open_shared())
    end
end
probe("the_collector") do p
    (made, ended, parts) = (M.db_made(), M.db_ended(), M.db_parts())
    for round in 1:40
        if isodd(round)
            litter(50)
        else
            fetch.([Threads.@spawn(litter(10)) for _ in 1:5])
        end
        GC.gc(round % 4 == 0)
    end
    for _ in 1:6; GC.gc(true); yield(); end
    n = M.db_made() - made
    n == 40 * 50 * 5 || push!(p, "made $n")
    # The last few may still be on a stack or in a task.
    left = M.db_parts() - parts
    0 <= left <= 50 || push!(p, "$left of $n objects not ended")
    M.db_ended() - ended == n - left || push!(p, "$(M.db_ended() - ended) ended of $(n - left)")
end

println("PROBE_DONE")
