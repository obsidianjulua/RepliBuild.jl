# Subprocess probe for test_string_members_live.jl: a std::string that is a
# member of a record, read from Julia through the wrapper of
# string_members_test. A string read from the wrong place is a read through a
# stale pointer, so this runs in a child. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_members.jl <wrapper_path>

using RepliBuild

wrapper, = ARGS
const M = include(wrapper)
const Owned = RepliBuild.CxxObjects.Owned
const member = RepliBuild.member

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
raised(f) = try f(); nothing catch e; e end
collect_all() = (for _ in 1:4; GC.gc(true); end; nothing)
# A function that returns a type naming std::string has libstdc++'s ABI tag in
# its symbol, and in its Julia name; libc++ has no tag.
lib(name) = getfield(M, isdefined(M, Symbol("ppl_", name)) ? Symbol("ppl_", name) : Symbol("ppl_", name, "_abi_cxx11"))

const LONG = "a name much longer than the buffer a short string keeps inside itself"

probe("a_held_object") do p
    # Returned by value: held where C++ built it, and its string member reads
    # as a String. Short (inside the object) and long (on the heap).
    a = M.ppl_make_person(1, "ann", 2.0)
    a isa Owned || push!(p, "make_person: got a $(typeof(a))")
    check(p, "short", (a.name, typeof(a.name)), ("ann", String))
    check(p, "the other fields", (a.id, a.score), (Cint(1), 2.0))
    check(p, "long", M.ppl_make_person(2, LONG, 0.0).name, LONG)
    check(p, "empty", M.ppl_make_person(3, "", 0.0).name, "")
    check(p, "not UTF-8", M.ppl_make_person(4, "\xff\xfe", 0.0).name, "\xff\xfe")
    check(p, "member() says the same", (member(a, :name), member(a, :id)), ("ann", Cint(1)))
    # The String is a copy: it outlives the object.
    names = String[M.ppl_make_person(i, "person $i " * "x"^i, 0.0).name for i in 1:200]
    collect_all()
    check(p, "200 copies after their objects are gone", names, ["person $i " * "x"^i for i in 1:200])
    # A released object has no members.
    RepliBuild.release!(a)
    e = raised(() -> a.name)
    (e isa ArgumentError && occursin("was released", e.msg)) || push!(p, "released: got $(repr(e))")
    e = raised(() -> member(a, :name))
    (e isa ArgumentError && occursin("was released", e.msg)) || push!(p, "released, member: got $(repr(e))")
end

probe("through_a_pointer") do p
    # One the library owns: read where it is, each time.
    q = M.ppl_first_person()
    q isa Ptr{M.Person} || push!(p, "first_person: got a $(typeof(q))")
    check(p, "name", member(q, :name), "the first person, with a name longer than the short buffer")
    check(p, "a plain member", (member(q, :id), member(q, :score)), (Cint(7), 1.5))
    # The library changes the string: short to long (the characters move to
    # the heap) and back. Every read is of the string as it is now.
    s = M.ppl_shared_person()
    check(p, "before", member(s, :name), "short")
    M.ppl_rename(s, LONG)
    check(p, "after it grew", (member(s, :name), M.ppl_name_length(s)), (LONG, length(LONG)))
    M.ppl_rename(s, "tiny")
    check(p, "after it shrank", member(s, :name), "tiny")
    M.ppl_rename(s, "short")
    # A copy of the struct has the string's bytes, and is not read as text.
    v = unsafe_load(q)
    check(p, "a copied struct keeps the bytes", typeof(v.name), NTuple{sizeof(v.name), UInt8})
    e = raised(() -> member(Ptr{M.Person}(C_NULL), :name))
    (e isa ArgumentError && occursin("null", e.msg)) || push!(p, "null: got $(repr(e))")
end

probe("inside_another_record") do p
    t = M.ppl_make_tagged("lbl", 2, "bob", LONG)
    check(p, "its own strings", (t.label, t.note), ("lbl", LONG))
    check(p, "the string of the record it holds", member(t, :owner, :name), "bob")
    check(p, "a plain member of that record", member(t, :owner, :id), Cint(2))
    # The record it holds, as a field, is a copy: bytes.
    check(p, "the held record as a field is a copy", typeof(t.owner.name), NTuple{sizeof(t.owner.name), UInt8})
    g = M.ppl_shared_tagged()
    check(p, "through a pointer, two levels", (member(g, :label), member(g, :owner, :name), member(g, :note)),
          ("shared label", "inner", "a note that is longer than any short string buffer"))
    e = raised(() -> member(t, :owner, :nope))
    (e isa ArgumentError && occursin("no field of that name", e.msg)) || push!(p, "no such member: got $(repr(e))")
    e = raised(() -> member(t))
    e isa ArgumentError || push!(p, "no path: got $(repr(e))")
end

probe("which_members_are_text") do p
    s = M.ppl_make_settings(LONG, 3)
    # A string with its own allocator is read the same way.
    check(p, "own allocator", s.title, LONG)
    check(p, "a plain member beside it", s.level, Cint(3))
    # A wide string is text of its own kind (test_text_positions_live.jl).
    check(p, "a wide string is a String", s.wide isa String, true)
    # Not text: an array of strings, a pointer to a string.
    check(p, "an array of strings is its bytes", typeof(s.tags), NTuple{sizeof(s.tags), UInt8})
    check(p, "a pointer to a string is an address", typeof(s.linked), Ptr{Cvoid})
    check(p, "…which the library reads", s.linked != C_NULL, true)
end

probe("a_pair_holding_one") do p
    pr = lib("make_pair_of")("hello pair", 3)
    pr isa Owned || push!(p, "make_pair_of: got a $(typeof(pr))")
    check(p, "first", (pr.first, pr.second), ("hello pair", Cint(3)))
    check(p, "first, long", lib("make_pair_of")(LONG, 4).first, LONG)
end

println("PROBE_DONE")
