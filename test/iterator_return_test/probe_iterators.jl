# Subprocess probe for test_iterator_returns_live.jl. A wrong return convention
# here reads the wrong register or dereferences a box, so this runs in a child.
# Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_iterators.jl <wrapper_path>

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
check(p, what, got, want) = got == want || push!(p, "$what: got $got, want $want")

# The iterator is the record itself: one pointer at an Item, read here as the
# library laid the Items out (a = 1, 3, 5; b = 2.0, 4.0, 6.0).
item(it) = unsafe_load(getfield(it, :_M_current))

const BAG = M.ManagedBag()
const H = BAG.handle

probe("begin_plain_call") do p
    it = M.vit_Bag_begin(H)
    check(p, "the value's size", sizeof(it), 8)
    check(p, "begin()->a", item(it).a, 1)
    check(p, "count", M.vit_Bag_count(H), 3)
end

probe("end_plain_call") do p
    b = M.vit_Bag_begin(H)
    e = M.vit_Bag_end(H)
    check(p, "end - begin in bytes", Int(getfield(e, :_M_current) - getfield(b, :_M_current)),
          3 * sizeof(M.Item))
end

probe("first_through_thunk") do p
    it = M.vit_Bag_first(H)
    check(p, "first() is begin()", getfield(it, :_M_current), getfield(M.vit_Bag_begin(H), :_M_current))
    check(p, "first()->a", item(it).a, 1)
end

probe("last_through_thunk") do p
    it = M.vit_Bag_last(H)
    check(p, "last()->a", item(it).a, 5)
    check(p, "last()->b", item(it).b, 6.0)
end

probe("const_iterator_plain_call") do p
    it = M.vit_Bag_cbegin(H)
    check(p, "cbegin()->b", item(it).b, 2.0)
    check(p, "read_b(cbegin())", M.vit_Bag_read_b(H, it), 2.0)
end

# The iterator a call returned, passed back by value: the library dereferences it.
probe("passed_back_plain_call") do p
    check(p, "read_a(begin())", M.vit_Bag_read_a(H, M.vit_Bag_begin(H)), 1)
    check(p, "read_a(last())", M.vit_Bag_read_a(H, M.vit_Bag_last(H)), 5)
end

probe("passed_back_through_thunk") do p
    check(p, "read_a_checked(first())", M.vit_Bag_read_a_checked(H, M.vit_Bag_first(H)), 1)
    check(p, "read_a_checked(last())", M.vit_Bag_read_a_checked(H, M.vit_Bag_last(H)), 5)
end

probe("distance") do p
    check(p, "distance(begin, end)", M.vit_Bag_distance(H, M.vit_Bag_begin(H), M.vit_Bag_end(H)), 3)
end

probe("free_function") do p
    it = M.vit_next_item(M.vit_Bag_begin(H))
    check(p, "next_item(begin())->a", M.vit_Bag_read_a(H, it), 3)
    check(p, "twice", item(M.vit_next_item(it)).a, 5)
end

# A cursor C++ returns through a hidden pointer: built in the caller's buffer
# by the thunk, held, and lent back to a by-value parameter.
probe("nontrivial_copy_through_thunk") do p
    c = M.vit_Bag_cursor(H)
    check(p, "the cursor's item", unsafe_load(c.p).a, 3)
    check(p, "read_cursor(cursor())", M.vit_Bag_read_cursor(H, c), 3)
end

println("PROBE_DONE")
