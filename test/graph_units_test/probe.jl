# Subprocess probe for test_graph_units_live.jl: calls, through the graph
# module, what the generated units of each library put in it. In a child so a
# wrong binding cannot take the suite down; run with two threads (the
# thread-local case). Prints one "PROBE <case>: PASS|FAIL …" line each, then
# PROBE_DONE.
# Run: julia --project=<RepliBuild> --threads=2 probe.jl <graph module path>

using RepliBuild

graph_file, = ARGS
const G = include(graph_file)
const S = G.Shapes
const W = G.Scene

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $name: ", verdict)
end

check(p, what, got, want) = got == want || push!(p, "$what: got $(repr(got)), want $(repr(want))")

function with_storage(f, M, sym::Symbol)
    mem = Libc.malloc(M.struct_size(sym))
    try
        f(mem)
    finally
        Libc.free(mem)
    end
end

# An inline constructor and inline members nothing in shapes uses: the forced
# unit defined them.
probe("inline_constructor_and_members") do p
    with_storage(S, :Rect) do r
        S.gu_Rect_Rect(r, 2, 3)
        check(p, "area", S.gu_Rect_area(r), 6)
        check(p, "width", S.gu_Rect_width(r), 2)
    end
end

# Out-of-line members called with their defaults left out.
probe("default_arguments") do p
    with_storage(S, :Rect) do r
        S.gu_Rect_Rect(r, 2, 3)
        check(p, "scaled(4)", S.gu_Rect_scaled(r, 4), 27)          # 6*4 + 3
        check(p, "scaled(4, 0)", S.gu_Rect_scaled(r, 4, 0), 24)
        check(p, "grow(1)", S.gu_Rect_grow(r, 1), 12)              # (2+1) * (3+1)
    end
end

# Gauge::read() is forced beside twice(), whose row needs a symbol defined nowhere.
probe("member_beside_undefined") do p
    with_storage(S, :Gauge) do g
        S.gu_Gauge_Gauge(g, 9)
        check(p, "read", S.gu_Gauge_read(g), 9)
        isdefined(S, :gu_Gauge_twice) && push!(p, "twice is bound")
    end
end

# Static members called with their defaults left out, beside a static overload
# a pointer chooses: a String goes to open(path), a handle to open(h).
probe("static_defaults") do p
    check(p, "open(path)", S.gu_Store_open("abc"), 32)
    check(p, "open(path, mode)", S.gu_Store_open("abc", 4), 34)
    check(p, "open(handle)", S.gu_Store_open(Ref(S.Handle(Cint(7)))), 7)
    check(p, "count()", S.gu_Store_count(), 105)
    check(p, "count(extra)", S.gu_Store_count(1), 101)
end

# A constructor the library defines and keeps hidden, exported by the unit's link.
probe("hidden_constructor") do p
    with_storage(S, :Hidden) do h
        S.gu_Hidden_Hidden(h, 7)
        check(p, "value", S.gu_Hidden_value(h), 7)
        isdefined(S, :gu_Hidden_doubled) && push!(p, "the hidden member doubled() is bound")
    end
end

# A class with a destructor returned by value is held where C++ built it and
# ended: by `release!`, and by the collector.
probe("held_and_ended") do p
    base = S.gu_Label_alive()
    l = S.gu_make_label("abcd")
    check(p, "type", typeof(l), RepliBuild.CxxObjects.Owned{S.Label})
    check(p, "size", S.gu_Label_size(l), 4)
    check(p, "alive while held", S.gu_Label_alive(), base + 1)
    RepliBuild.release!(l)
    check(p, "alive after release!", S.gu_Label_alive(), base)
    for _ in 1:100
        S.gu_make_label("x")
    end
    for _ in 1:5
        GC.gc(true)
        S.gu_Label_alive() == base && break
        sleep(0.05)
    end
    check(p, "alive after collection", S.gu_Label_alive(), base)
end

# The standard library's string and vector, from and to Julia values.
probe("strings_and_vectors") do p
    check(p, "text_length", S.gu_text_length("hello"), 5)
    check(p, "shout", S.gu_shout("hi"), "HI!")
    check(p, "vsum", S.gu_vsum(Int32[1, 2, 3]), 6)
    check(p, "iota", S.gu_iota(4), Int32[0, 1, 2, 3])
end

# The thread-local global through its accessor: one instance per thread.
probe("thread_local") do p
    Threads.nthreads() >= 2 || (push!(p, "needs two threads"); return)
    main = Threads.threadid()
    before = S.gu_tls_hits()
    S.gu_bump_hits()
    check(p, "main thread", S.gu_tls_hits(), before + 1)
    other = nothing
    for _ in 1:10_000
        r = fetch(Threads.@spawn Threads.threadid() == main ? nothing : S.gu_tls_hits())
        r === nothing || (other = r; break)
    end
    check(p, "another thread's own instance", other, 0)
end

# scene's own inline constructor, inline member and default argument.
probe("scene_units") do p
    with_storage(W, :Stage) do s
        W.gu_Stage_Stage(s, 2, 3)
        check(p, "count", W.gu_Stage_count(s), 5)
        r = Ref(S.Rect(Cint(2), Cint(2)))
        check(p, "total_area(r)", W.gu_Stage_total_area(s, r), 40)        # 5 * 2 * 4
        check(p, "total_area(r, 1)", W.gu_Stage_total_area(s, r, 1), 20)
    end
end

# A class of shapes returned by scene is held and ended by scene's own unit.
probe("scene_held") do p
    base = S.gu_Label_alive()
    with_storage(W, :Stage) do s
        W.gu_Stage_Stage(s, 1)
        t = W.gu_Stage_title(s)
        check(p, "type", typeof(t), RepliBuild.CxxObjects.Owned{S.Label})
        check(p, "size", S.gu_Label_size(t), 5)
        RepliBuild.release!(t)
    end
    check(p, "alive after release!", S.gu_Label_alive(), base)
end

# A Label each library made passes by value into the other's function: one
# Julia type, a copy made for each call and ended after it, and each object
# ended once, by the library that built it. Each wrapper holds its own Kind
# for Label today (the owner's is not built); this pins what that gives.
probe("cross_library_by_value") do p
    base = S.gu_Label_alive()
    a = S.gu_make_label("abc")                      # made by shapes
    with_storage(W, :Stage) do s
        W.gu_Stage_Stage(s, 1)
        b = W.gu_Stage_title(s)                     # made by scene
        check(p, "types", (typeof(a), typeof(b)),
              (RepliBuild.CxxObjects.Owned{S.Label}, RepliBuild.CxxObjects.Owned{S.Label}))
        check(p, "shapes' object into scene", W.gu_label_chars(a), 3)
        check(p, "scene's object into shapes", S.gu_label_size_of(b), 5)
        check(p, "alive after the calls", S.gu_Label_alive(), base + 2)   # the calls' copies are ended
        RepliBuild.release!(a)
        RepliBuild.release!(b)
        check(p, "alive after release!", S.gu_Label_alive(), base)
        RepliBuild.release!(a)                      # a second release ends nothing
        a = b = nothing
        for _ in 1:3
            GC.gc(true)
        end
        check(p, "ended once", S.gu_Label_alive(), base)
    end
end

@noinline function _nodes_made(n)
    for _ in 1:n
        S.ManagedNode(1)
    end
    return nothing
end

# Made with C++ new from Julia, owned by the Managed type: the class's own
# operator new ran, the object passes where Node*, const Node& and its base's
# this are taken, `release!` ends it once, and the collector ends the rest.
probe("made_with_new") do p
    base = S.gu_Node_live()
    n = S.ManagedNode(5)                               # tag left out: 7
    check(p, "type", typeof(n), S.ManagedNode)
    check(p, "on_heap", S.gu_Node_on_heap(n), true)
    check(p, "value", S.gu_Node_value(n), 5)
    check(p, "as Node*", S.gu_node_ptr_value(n), 6)
    check(p, "as const Node&", S.gu_node_value(n), 5)
    check(p, "as its base", S.gu_Tagged_tag(n), 7)
    check(p, "tag given", S.gu_Tagged_tag(S.ManagedNode(1, 3)), 3)
    check(p, "alive", S.gu_Node_live() >= base + 1, true)
    RepliBuild.release!(n)
    RepliBuild.release!(n)                             # ended once
    released = try S.gu_Node_value(n); "no error" catch e; sprint(showerror, e) end
    occursin("released", released) || push!(p, "a released object passed on: $released")
    # Left to the collector: made in a function of their own, so no frame of
    # this one holds any, and counted against the objects alive before.
    before = S.gu_Node_live()
    _nodes_made(2000)
    for _ in 1:5
        GC.gc(true)
        S.gu_Node_live() <= before && break
        sleep(0.05)
    end
    check(p, "all left to the collector ended", S.gu_Node_live() <= before, true)
    # A class with no deleting destructor: the build's delete owns it.
    lb = S.gu_Label_alive()
    l = S.ManagedLabel("abc")
    check(p, "label size", S.gu_Label_size(l), 3)
    RepliBuild.release!(l)
    check(p, "label ended", S.gu_Label_alive(), lb)
    # A pointer the library keeps gets no owning `_safe` form from that
    # delete: it ends what ManagedLabel made, not what the library hands out.
    check(p, "kept label read", S.gu_Label_size(S.gu_shared_label()), 4)
    check(p, "kept label not owned", isdefined(S, :gu_shared_label_safe), false)
    # Plain data is a Julia value: no Managed type makes it with new.
    isdefined(S, :ManagedRect) && hasmethod(S.ManagedRect, Tuple{Int,Int}) && push!(p, "Rect is made with new")
end

# table exports constants and no function: its wrapper reads them, and scene,
# which links it, reads them too.
probe("constants_alone") do p
    T = G.Table
    check(p, "kAnswerTable", T.gu_kAnswerTable(), (Cint(40), Cint(1), Cint(1)))
    check(p, "kNullChars", unsafe_string(Ptr{UInt8}(T.gu_kNullChars_ptr())), "(null)")
    check(p, "scene reads them", W.gu_table_answer(), 42)
end

# What shapes defines is shapes' alone: one Julia type, and Rect's inline
# members bound by shapes' wrapper, never again by scene's.
probe("one_owner") do p
    check(p, "Rect", W.Rect === S.Rect, true)
    check(p, "Label", W.Label === S.Label, true)
    for f in (:gu_Rect_area, :gu_Rect_width, :gu_Rect_Rect, :gu_Rect_scaled, :gu_Cell_Cell)
        isdefined(W, f) && push!(p, "scene binds $f")
    end
end

# Cell() = default, bound through the whole call shapes' unit writes; Cell by
# value into each library's function.
probe("whole_call") do p
    with_storage(S, :Cell) do c
        S.gu_Cell_Cell(c)                               # makes nothing: trivial
        S.gu_Cell_Cell(c, 4)
        check(p, "get", S.gu_Cell_get(c), 4)
    end
    check(p, "cell_twice", S.gu_cell_twice(S.Cell(Clong(5))), 10)
    check(p, "cell_thrice", W.gu_cell_thrice(S.Cell(Clong(5))), 15)
    check(p, "one Cell", W.Cell === S.Cell, true)
end

# A heap row of each library with the same parameters: each library's own
# class, made by its own function.
probe("rows_apart") do p
    a = S.ManagedAcc(1.5)
    b = W.ManagedAbc(1.5)
    check(p, "types", (typeof(a), typeof(b)), (S.ManagedAcc, W.ManagedAbc))
    check(p, "shapes' Acc", S.gu_Acc_get(a), 1.5)
    check(p, "scene's Abc", W.gu_Abc_get(b), 3.0)
    RepliBuild.release!(a)
    RepliBuild.release!(b)
end

println("PROBE_DONE")
