# Subprocess probe for test_held_elements_live.jl: containers read where they are, and
# containers made in Julia that last. A view that kept an address would read freed memory
# here, so this runs in a child. Prints one "PROBE <case>: PASS|FAIL …" line each, then
# PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_held.jl <wrapper_path>

using RepliBuild
using RepliBuild: elements, member, release!

const M = include(ARGS[1])

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e, catch_backtrace()), 900)
    end
    println("PROBE $name: ", replace(verdict, '\n' => " | "))
    flush(stdout)
end
check(p, what, got, want) = (isequal(got, want) && typeof(got) == typeof(want)) ||
    push!(p, "$what: got $(repr(got))::$(typeof(got)), want $(repr(want))::$(typeof(want))")
raised(f) = try f(); nothing catch e; e end
refused(p, what, f, says) = (e = raised(f); (e isa ArgumentError && occursin(says, e.msg)) || push!(p, "$what: $(e === nothing ? "no error" : sprint(showerror, e))"))
bounds(p, what, f) = (e = raised(f); e isa BoundsError || push!(p, "$what: $(e === nothing ? "no error" : sprint(showerror, e))"))
# A function whose symbol names std::string may have libstdc++'s ABI tag.
function lib(name)
    s = Symbol("held_", name)
    return getfield(M, isdefined(M, s) ? s : Symbol(s, "_abi_cxx11"))
end
lib(name, form) = (s = Symbol("held_", name, form); getfield(M, isdefined(M, s) ? s : Symbol("held_", name, "_abi_cxx11", form)))
live() = Int(M.held_live_parts())
collected() = for _ in 1:3; GC.gc(true); end
# Takes the memory a container gave back, so that a read of it does not find the old values.
scribble() = for n in (8, 16, 24, 32, 48, 64, 128, 256, 512), _ in 1:50
    q = ccall(:malloc, Ptr{UInt8}, (Csize_t,), n)
    ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), q, 0x5a, n)
    push!(SCRIBBLED, q)
end
const PARTS = Ref{Any}(nothing)
const SCRIBBLED = Ptr{UInt8}[]
const LONG = "a word that is longer than a short string's own buffer"

# What a loop in a function reads.
function total(v)
    s = 0
    for x in v
        s += x
    end
    return s
end

probe("an_array_in_place") do p
    h = M.held_iota_held(5)
    v = elements(h)
    check(p, "kind", v isa AbstractVector{Cint}, true)
    check(p, "length", length(v), 5)
    check(p, "elements", (v[1], v[5], v[end]), (Cint(1), Cint(5), Cint(5)))
    check(p, "a loop", total(v), 15)
    check(p, "collect", collect(v), Cint[1, 2, 3, 4, 5])
    check(p, "generic code", (sum(v), maximum(v), v .+ 1, findfirst(==(3), v)), (15, Cint(5), [2, 3, 4, 5, 6], 3))
    bounds(p, "past the end", () -> v[6])
    bounds(p, "before the first", () -> v[0])
    v[3] = 700
    check(p, "written in place", Int(M.held_sum(h)), 712)
    check(p, "too large", raised(() -> v[1] = 2^40) isa InexactError, true)
    bounds(p, "a write past the end", () -> v[6] = 1)
    check(p, "a copy of the elements passes too", Int(M.held_sum(v)), 712)
    occursin("read in place", sprint(show, MIME("text/plain"), v)) || push!(p, "shown as " * sprint(show, MIME("text/plain"), v))
end

probe("the_library_resizes_it") do p
    h = M.held_iota_held(3)
    v = elements(h)
    M.held_grow(h, 1000)                       # the elements move
    scribble()
    check(p, "grown", (length(v), v[1], v[3], v[4], v[1003]), (1003, Cint(1), Cint(3), Cint(1000), Cint(1999)))
    M.held_shrink(h, 2)
    scribble()
    check(p, "shrunk", (length(v), collect(v)), (2, Cint[1, 2]))
    bounds(p, "an element that is gone", () -> v[3])
    # In the middle of a loop.
    seen = Int[]
    for x in v
        length(seen) == 0 && M.held_grow(h, 2)
        push!(seen, x)
    end
    check(p, "a loop follows", seen, [1, 2, 1000, 1001])
    n = 0
    for _ in v
        n += 1
        n == 1 && M.held_shrink(h, 1)
    end
    check(p, "a loop stops", n, 1)
    # An inner array whose outer one lost it, or moved.
    m = M.held_make_model()
    rows = elements(m, :rows)
    last_row = rows[4]
    first_row = rows[1]
    check(p, "a row", collect(last_row), Cint[4, 5, 6])
    M.held_drop_row(m)
    scribble()
    check(p, "a row that moved", collect(first_row), Cint[1])
    bounds(p, "a row that is gone", () -> last_row[1])
    bounds(p, "...its length", () -> length(last_row))
    # A map's value, by its key; a list's element, by where it is.
    t = elements(m, :tables)
    (a, b) = (t["a"], t["b"])
    chain = collect(elements(m, :chain))
    M.held_erase_table(m, "a")
    M.held_pop_chain(m)
    scribble()
    check(p, "a value that is there", collect(b), Cint[3])
    refused(p, "a value that is gone", () -> a[1], "no longer in its C++")
    check(p, "a node that is there", collect(chain[2]), Cint[3])
    refused(p, "a node that is gone", () -> length(chain[1]), "no longer in its C++")
end

probe("elements_of_every_kind") do p
    m = M.held_make_model()
    pts = elements(m, :points)
    check(p, "a struct", (pts[2].x, pts[2].y), (Cint(3), Cint(4)))
    pts[2] = M.Pt(30, 40)
    check(p, "a struct written", (member(m, :points)[2].x, member(m, :points)[2].y), (Cint(30), Cint(40)))
    check(p, "an enum", collect(elements(m, :modes)), [M.Mode(1), M.Mode(2)])
    rows = elements(m, :rows)
    check(p, "arrays", [collect(r) for r in rows], [Cint[1], Cint[2, 3], Cint[], Cint[4, 5, 6]])
    rows[2][1] = 22
    check(p, "an inner element written", member(m, :rows)[2], Cint[22, 3])
    refused(p, "an inner array is not replaced", () -> rows[1] = Cint[9], "no plain data")
    check(p, "text", collect(elements(m, :words)), ["alpha", "", LONG])
    refused(p, "text is not written", () -> elements(m, :words)[1] = "x", "no plain data")
    # Objects, where they are: none is made or ended. The count is of the whole
    # process, so what earlier cases left for the collector is ended first: a
    # model of theirs finalized between the two readings is no copy of ours.
    collected()
    before = live()
    ps = elements(m, :parts)
    check(p, "an object is a pointer", ps[2] isa Ptr{M.Part}, true)
    check(p, "...to it", [Int(M.held_id_of(q)) for q in ps], [1, 2, 3])
    check(p, "...whose members read", member(ps[3], :scores), Cint[3, 6, 9])
    check(p, "...and whose arrays do", total(elements(ps[2], :scores)), 12)
    RepliBuild.setmember!(ps[1], :id, 11)
    check(p, "...and are written", Int(M.held_id_of(ps[1])), 11)
    check(p, "objects two deep", [[Int(M.held_id_of(q)) for q in g] for g in elements(m, :groups)], [[4], [5, 6]])
    check(p, "a map's", Int(M.held_id_of(elements(m, :by_id)[9])), 9)
    check(p, "no copy was made", live(), before)
    sh = elements(m, :shared)
    check(p, "a smart pointer", (Int(M.held_id_of(sh[1])), sh[2]), (8, nothing))
    # The values are given back whole where a view is passed.
    check(p, "a view of objects passes", Int(M.held_part_ids(ps)), 1123)
    check(p, "...and one of arrays of them", Int(M.held_group_ids(elements(m, :groups))), 4056)
    check(p, "the copies are ended", live(), before)
end

probe("sets_maps_and_lists") do p
    m = M.held_make_model()
    ids = elements(m, :ids)
    check(p, "a set", (ids isa AbstractSet, length(ids), collect(ids)), (true, 3, Cint[1, 3, 5]))
    check(p, "in", (3 in ids, 4 in ids, 2^40 in ids), (true, false, false))
    attrs = elements(m, :attrs)
    check(p, "a map", (attrs isa AbstractDict{String,Cint}, length(attrs), Dict(attrs)), (true, 2, Dict("NORMAL" => Cint(1), "POSITION" => Cint(0))))
    check(p, "C++'s order", collect(keys(attrs)), ["NORMAL", "POSITION"])
    check(p, "by key", (attrs["NORMAL"], haskey(attrs, "x"), get(attrs, "x", -1), get(attrs, "POSITION", -1)), (Cint(1), false, -1, Cint(0)))
    check(p, "no such key", raised(() -> attrs["x"]) isa KeyError, true)
    check(p, "a key of another sort", raised(() -> attrs[1]) isa ArgumentError, true)
    t = elements(m, :tables)
    check(p, "arrays in a map", Dict(k => collect(v) for (k, v) in t), Dict("a" => Cint[1, 2], "b" => Cint[3]))
    t["a"][1] = 111
    check(p, "written there", member(m, :tables)["a"], Cint[111, 2])
    w = elements(m, :weights)
    check(p, "an unordered map", (w[2], sum(values(w))), (1.5, 2.0))
    check(p, "equal keys kept", collect(elements(m, :notes)), Pair{Cint,String}[1 => "one", 1 => "uno", 2 => "two"])
    check(p, "a list", [collect(c) for c in elements(m, :chain)], [Cint[1, 2], Cint[3]])
    check(p, "a deque", (length(elements(m, :queue)), collect(elements(m, :queue))), (2, [0.5, 1.5]))
    names = elements(lib("names", "_held")())
    check(p, "strings in a set", ("bob" in names, "Bob" in names, sort!(collect(names))), (true, false, ["ann", "bob"]))
    loose = elements(lib("loose", "_held")())
    check(p, "the type's own comparison", ("ANN" in loose, "carl" in loose), (true, false))
end

probe("a_library_s_own") do p
    b = M.held_bag_of_held(3)
    v = elements(b)
    check(p, "its array", (v isa AbstractVector, v[3], total(v)), (true, Cint(3), 6))
    v[1] = 100
    check(p, "written", Int(M.held_bag_sum(b)), 105)
    M.held_bag_add(b, 7)
    check(p, "grown", collect(v), Cint[100, 2, 3, 7])
    s = elements(M.held_sealed_of_held(2))
    check(p, "one nobody may change", collect(s), Cint[1, 2])
    refused(p, "...is not", () -> s[1] = 5, "hands its elements out as `const`")
    e = raised(() -> elements(M.held_split_of_held(5))[1])
    check(p, "one in two blocks", e isa ErrorException && occursin("one after another", e.msg), true)
end

probe("through_a_pointer") do p
    m = M.held_the_model()
    r = M.held_Model_numbers_ref(m)
    v = elements(r)
    check(p, "a reference", collect(v), Cint[10, 20, 30, 40])
    v[1] = 11
    c = elements(M.held_Model_numbers_const_ptr(m))
    check(p, "a const reference reads", c[1], Cint(11))
    refused(p, "...and is not written", () -> c[1] = 5, "gave it as `const`")
    a = elements(M.held_Model_numbers_at(m))
    a[2] = 21
    check(p, "a pointer", collect(c), Cint[11, 21, 30, 40])
    M.held_append(r, 50)
    check(p, "...passes where the type is taken", (length(c), Int(M.held_sum_at(r)), Int(M.held_which(r))), (5, 152, 105))
    d = elements(lib("Model_attrs_const", "_ptr")(m))
    check(p, "a map", d["NORMAL"], Cint(1))
    check(p, "a list", length(elements(lib("Model_chain_ref")(m))), 2)
    check(p, "a member through one", elements(m, :numbers)[5], Cint(50))
    refused(p, "a const member", () -> elements(m, :fixed)[1] = 1, "`const`")
    check(p, "...reads", collect(elements(m, :fixed)), Cint[7, 8])
end

probe("what_is_refused") do p
    m = M.held_make_model()
    refused(p, "an object that is no container", () -> elements(m), "elements(x, :name)")
    refused(p, "a member that is none", () -> elements(m, :id), "no container")
    refused(p, "an optional", () -> elements(m, :level), "has no elements to visit")
    refused(p, "an untyped pointer", () -> elements(Ptr{Cvoid}(8)), "does not say what it points at")
    refused(p, "a null pointer", () -> elements(Ptr{M.Model}(0), :numbers), "null")
    refused(p, "a Julia vector", () -> elements([1, 2]), "Vector{Int64}")
    refused(p, "a number", () -> elements(1), "no C++ container")
    h = M.held_iota_held(3)
    v = elements(h)
    row = elements(m, :rows)[2]
    release!(h)
    release!(m)
    refused(p, "a released one", () -> v[1], "was released")
    refused(p, "...its length", () -> length(v), "was released")
    refused(p, "a member of a released one", () -> row[1], "was released")
    refused(p, "a new view of one", () -> elements(h), "was released")
    x = M.std_vector_int([1])
    y = elements(x)
    M.held_sum_value(RepliBuild.move(x))
    refused(p, "one that was moved", () -> y[1], "was moved")
end

probe("a_view_keeps_its_owner") do p
    views() = [elements(M.held_make_model(), :rows)[4] for _ in 1:20]
    vs = views()
    collected()
    scribble()
    check(p, "read after a collection", all(v -> collect(v) == Cint[4, 5, 6], vs), true)
end

probe("one_that_lasts") do p
    x = M.std_vector_int([1, 2, 3])
    check(p, "what it holds", collect(elements(x)), Cint[1, 2, 3])
    M.held_keep(x)
    m = M.std_map_std_string_int(Dict("a" => 10))
    M.held_keep_map(m)
    collected()
    scribble()
    check(p, "kept and read later", Int(M.held_kept_sum()), 16)
    M.held_kept_append(100)
    check(p, "the library's writes are in it", (collect(elements(x)), elements(m)["kept"]), (Cint[1, 2, 3, 100], Cint(100)))
    M.held_forget()
    # Every position.
    check(p, "by const&", Int(M.held_sum(x)), 106)
    check(p, "by value", (Int(M.held_sum_value(x)), length(elements(x))), (106, 4))
    check(p, "by pointer", Int(M.held_sum_at(x)), 106)
    M.held_append(x, 5)
    check(p, "by a reference it is written through", elements(x)[5], Cint(5))
    check(p, "a map written", (Int(M.held_bump(m)), elements(m)["a"]), (3, Cint(11)))
    # (An overload told apart by the element type alone cannot tell two held objects apart.)
    check(p, "an overload", (Int(M.held_which(elements(x))), Int(M.held_which(elements(M.std_vector_double([1.0]))))), (105, 201))
    b = M.make_Bag(1:3)
    M.held_bag_add(b, 4)
    check(p, "a library's own", (Int(M.held_bag_sum(b)), Int(M.held_bag_value(b)), Int(M.held_bag_sum(b))), (10, 1010, 10))
    check(p, "empty", (length(elements(M.std_vector_int())), length(elements(M.std_map_std_string_int()))), (0, 0))
    check(p, "from any iterable", collect(elements(M.std_vector_int(i^2 for i in 1:3))), Cint[1, 4, 9])
    check(p, "too large an element", raised(() -> M.std_vector_int([2^40])) isa InexactError, true)
    refused(p, "no vector", () -> M.std_vector_int(3), "a vector goes there")
    check(p, "its own comparator is in the name", "ANN" in elements(getfield(M, :std_set_std_string_held_NoCase)(["Ann"])), true)
    check(p, "not exported", any(n -> startswith(String(n), "std_vector_"), names(M)), false)
end

probe("ended_once") do p
    collected()          # the earlier cases' objects are ended before the count is taken
    before = live()
    make(n) = (for _ in 1:n; x = M.std_vector_held_Part([elements(PARTS[])[1]]); length(elements(x)); end)
    PARTS[] = M.held_parts_held(2)
    make(3000)
    x = M.std_vector_held_Part(elements(PARTS[]))
    check(p, "copies of the elements", Int(M.held_part_ids(x)), 12)
    release!(x)
    release!(x)
    x = nothing
    collected()
    check(p, "each ended once", live() - before, 2)
    release!(PARTS[])
    check(p, "and the last ones", live(), before)
end


println("PROBE_DONE")
