# Subprocess probe for test_members_live.jl: the members of C++ objects read and
# written from Julia, through the wrapper of members_test. A member read or written
# wrong is a stray read or a double free, so this runs in a child. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_members.jl <wrapper_path>

using RepliBuild

const M = include(ARGS[1])
const Owned = RepliBuild.CxxObjects.Owned
const member = RepliBuild.member
const setmember! = RepliBuild.setmember!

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
# A function whose symbol names std::string has libstdc++'s ABI tag.
function lib(name)
    s = Symbol("lib_", name)
    return getfield(M, isdefined(M, s) ? s : Symbol(s, "_abi_cxx11"))
end
describe(r) = lib("describe")(r)
says(p, what, r, text) = (d = describe(r); occursin(text, d) || push!(p, "$what: C++ says $d, want $text"))
live() = (Int(lib("made")()), Int(lib("ended")()))
collected() = for _ in 1:3; GC.gc(true); end
const Mode = M.Mode
const LONG = "a name longer than a short string's own buffer"

# What `make_record` sets, by what reads it.
function reads_a_record(p, get)
    check(p, "int", get(:id), Int32(7))
    check(p, "double", get(:weight), 2.5)
    check(p, "bool", get(:on), true)
    check(p, "enum", get(:mode), Mode(7))
    check(p, "struct", get(:at), M.Vec3(1, 2, 3))
    check(p, "array", get(:grid), (Int32(4), Int32(5), Int32(6)))
    check(p, "string", get(:name), LONG)
    check(p, "vector<int>", get(:numbers), Int32[1, 2, 3])
    parts = get(:parts)
    check(p, "vector<Part>", [Int(lib("part_id")(x)) for x in parts], [1, 2])
    eltype(parts) <: Owned || push!(p, "its elements are $(eltype(parts))")
    check(p, "a member of an element", [x.label for x in parts], ["one", "two"])
    check(p, "vector<string>", get(:words), ["alpha", ""])
    check(p, "map", get(:attrs), Dict{String,Int32}("POSITION" => 0, "NORMAL" => 1))
    check(p, "unordered_map", get(:weights), Dict{Int32,Float64}(1 => 0.5, 2 => 1.5))
    check(p, "set", get(:ids), Set(Int32[1, 2, 3]))
    check(p, "list", get(:chain), Int32[5, 4])
    check(p, "optional<string>", get(:note), "noted")
    check(p, "optional<int>", get(:level), Int32(3))
    check(p, "variant", get(:value), "text")
    s = get(:shared)
    s isa Ptr{M.Part} || push!(p, "shared_ptr: $(typeof(s))")
    check(p, "what it points at", (Int(lib("part_id")(s)), member(s, :label)), (5, "shared"))
end

probe("read_a_held_object") do p
    r = lib("make_record")()
    reads_a_record(p, n -> member(r, n))
    reads_a_record(p, n -> getproperty(r, n))
    check(p, "a Ref of it", member(Ref(r), :numbers), Int32[1, 2, 3])
    e = lib("empty_record")()
    check(p, "empty ones", (e.numbers, e.attrs, e.ids, e.note, e.level, e.value, e.shared, e.name),
          (Int32[], Dict{String,Int32}(), Set{Int32}(), nothing, nothing, Int32(0), nothing, ""))
end

probe("read_through_a_pointer") do p
    s = lib("the_special")()
    s isa Ptr{M.Special} || push!(p, "it is a $(typeof(s))")
    reads_a_record(p, n -> member(s, n))
    check(p, "the class's own", member(s, :extra), [0.5])
end

probe("paths") do p
    r = lib("make_record")()
    check(p, "three deep, text", member(r, :middle, :inner, :text), "deep")
    check(p, "three deep, a vector", member(r, :middle, :inner, :codes), Int32[8, 9])
    check(p, "three deep, a number", member(r, :middle, :inner, :depth), Int32(3))
    check(p, "a map of vectors", member(r, :middle, :table), Dict{String,Vector{Int32}}("a" => [1], "b" => []))
    check(p, "into a plain struct", member(r, :at, :y), 2.0f0)
    setmember!(r, :middle, :inner, :text, LONG)
    setmember!(r, :middle, :inner, :codes, [5])
    setmember!(r, :middle, :inner, :depth, 4)
    setmember!(r, :middle, :table, Dict("z" => 1:2))
    setmember!(r, :at, :y, 9)
    says(p, "written", r, "k=1 text=$LONG codes=[5] depth=4 table=[z[1 2]]")
    says(p, "written", r, "at=1,9,3")
    refused(p, "through a container", () -> member(r, :numbers, :size), "a path goes on only through a record")
    refused(p, "no such member", () -> member(r, :middle, :nothing_here), "no field of that name")
end

probe("in_place") do p
    # C++ changes the object, and a later read has it: nothing is read from a copy.
    r = lib("make_record")()
    before = (r.name, r.numbers, r.attrs)
    lib("change")(r)
    check(p, "after C++ changed it", (r.name, r.numbers, r.attrs["new"], r.id), ("changed", Int32[1, 2, 3, 99], Int32(5), Int32(-1)))
    check(p, "what was read is a copy", before, (LONG, Int32[1, 2, 3], Dict{String,Int32}("POSITION" => 0, "NORMAL" => 1)))
    v = r[]
    refused(p, "a copied struct", () -> member(v, :numbers), "is a copy of a C++ object's bytes")
    refused(p, "a Ref of one", () -> member(Ref(v), :numbers), "is a copy of a C++ object's bytes")
    refused(p, "writing one", () -> setmember!(v, :numbers, [1]), "is a copy of a C++ object's bytes")
    v.numbers isa NTuple{24,UInt8} || push!(p, "a copied struct's member is $(typeof(v.numbers))")
end

probe("write_each_kind") do p
    r = lib("empty_record")()
    setmember!(r, :id, 5) === r || push!(p, "it returns something else than the object")
    setmember!(r, :weight, 1)
    setmember!(r, :on, true)
    setmember!(r, :mode, Mode(3))
    setmember!(r, :at, M.Vec3(4, 5, 6))
    setmember!(r, :grid, [7, 8, 9])
    setmember!(r, :raw, (1, 2, 3, 4))
    setmember!(r, :where, member(lib("the_special")(), :where))
    setmember!(r, :name, LONG)
    setmember!(r, :numbers, 1:3)
    setmember!(r, :parts, [lib("make_part")(8, "eight"), lib("make_part")(9, "nine")])
    setmember!(r, :words, ["x", LONG])
    setmember!(r, :attrs, Dict("a" => 1, "b" => 2))
    setmember!(r, :weights, Dict(3 => 1.25))
    setmember!(r, :ids, [3, 1])
    setmember!(r, :chain, (6, 7))
    setmember!(r, :note, "n")
    setmember!(r, :level, 12)
    setmember!(r, :value, "v")
    d = describe(r)
    want = "id=5 weight=1 on=1 mode=3 at=4,5,6 grid=7,8,9 tag= raw=1,4 where=11 name=$LONG numbers=[1 2 3] parts=[8:eight 9:nine] " *
           "words=[x $LONG] attrs=[a=1 b=2] weights=[3=1.25] ids=[1 3] chain=[6 7] note=n level=12 value=str:v shared=-1"
    startswith(d, want) || push!(p, "C++ has $d")
    setmember!(r, :mode, 7)                                     # an enum by its integer
    setmember!(r, :value, 4)
    setmember!(r, :note, nothing)
    setmember!(r, :level, nothing)
    setmember!(r, :numbers, Int[])
    setmember!(r, :name, "")
    d = describe(r)
    for t in ("mode=7", "value=int:4", "note=- level=-1", "numbers=[]", "name= ")
        occursin(t, d) || push!(p, "no `$t` in $d")
    end
    # A C++ object of the member's type: a copy of it.
    s = lib("make_record")()
    setmember!(r, :parts, s.parts)
    says(p, "held elements", r, "parts=[1:one 2:two]")
    # Through a pointer, and through an object made with new.
    q = lib("the_special")()
    setmember!(q, :extra, [1.5, 2.5])
    check(p, "through a pointer", lib("special_extra")(), "[1.5 2.5]")
    m = M.ManagedRecord()
    setmember!(m, :attrs, Dict("k" => 9))
    setmember!(m, :id, 1)
    says(p, "a Managed object", m, "attrs=[k=9]")
    check(p, "read back", (member(m, :attrs), member(m, :id), member(m, :shared)), (Dict{String,Int32}("k" => 9), Int32(1), nothing))
    RepliBuild.release!(m)
    raised(() -> member(m, :id)) isa ArgumentError || push!(p, "a released object is read")
end

probe("a_wrong_value_changes_nothing") do p
    r = lib("make_record")()
    was = describe(r)
    refused(p, "a number for a string", () -> setmember!(r, :name, 5), "takes a string")
    refused(p, "a string for a vector", () -> setmember!(r, :numbers, "12"), "takes a vector")
    refused(p, "strings for numbers in a map", () -> setmember!(r, :attrs, 5), "a dictionary goes there")
    refused(p, "a string for a number", () -> setmember!(r, :id, "7"), "takes a `Int32`")
    refused(p, "too few for an array", () -> setmember!(r, :grid, [1, 2]), "takes 3 values")
    refused(p, "another struct", () -> setmember!(r, :at, (1, 2, 3)), "takes a `")
    refused(p, "no alternative", () -> setmember!(r, :value, 1.5im), "none of its alternatives")
    refused(p, "a number for a pointer", () -> setmember!(r, :where, 5), "takes a pointer")
    raised(() -> setmember!(r, :id, 2^40)) isa InexactError || push!(p, "a number that does not fit")
    raised(() -> setmember!(r, :numbers, [1, 2^40])) isa InexactError || push!(p, "an element that does not fit")
    raised(() -> setmember!(r, :attrs, Dict("a" => 1, "b" => 2^40))) isa InexactError || push!(p, "a map's value that does not fit")
    refused(p, "no value", () -> setmember!(r, :id), "name the member to write")
    # Halfway: the second element's copy throws, and the first is ended.
    parts = [lib("make_part")(1, "fine"), lib("make_part")(2, "boom")]
    # The counts are the whole process's, and a collection can run between the
    # two readings. So what earlier cases and the refusals above left for the
    # collector is ended before the first reading, and `parts`, which nothing
    # uses after the call, is held until the second: ended in between, either
    # would be counted as ended with nothing made.
    collected()
    GC.@preserve parts begin
        before = live()
        e = raised(() -> setmember!(r, :parts, parts))
        after = live()
    end
    e isa Exception || push!(p, "an element that cannot be copied: no error")
    check(p, "copies made are ended", after[1] - before[1], after[2] - before[2])
    check(p, "C++ has what it had", describe(r), was)
end

probe("atomics_and_pointers") do p
    j = lib("the_job")()
    check(p, "atomics", (member(j, :count), member(j, :ready), member(j, :mode), member(j, :gauge)), (Int32(3), false, Mode(0), 0.0))
    check(p, "empty pointers", (member(j, :owned), member(j, :shared), member(j, :handle)), (nothing, nothing, nothing))
    # (A class the header only declares: nothing here could end one, and it is read.)
    member(j, :impl) isa Ptr || push!(p, "a class only declared: $(typeof(member(j, :impl)))")
    setmember!(j, :count, 41)
    setmember!(j, :ready, true)
    setmember!(j, :mode, Mode(7))
    setmember!(j, :gauge, 12.5)
    setmember!(j, :bag, [4, 5])
    setmember!(j, :record, :name, "inside")
    setmember!(j, :record, :numbers, [6])
    check(p, "C++ has them", lib("describe_job")(j), "count=41 ready=1 mode=7 gauge=12.5 bag=[4 5] name=inside numbers=[6]")
    raised(() -> setmember!(j, :gauge, 101)) isa ErrorException || push!(p, "a store that throws")
    check(p, "and is as it was", member(j, :gauge), 12.5)
    refused(p, "a string for an atomic", () -> setmember!(j, :count, "1"), "takes a `Int32`")
    raised(() -> setmember!(j, :count, 2^40)) isa InexactError || push!(p, "a count that does not fit")
    lib("give_job_a_part")(j)
    check(p, "pointers", (member(member(j, :owned), :label), member(member(j, :shared), :number), member(member(j, :handle), :number)),
          ("owned", Int32(22), Int32(21)))
    check(p, "an atomic pointer", member(j, :current), Ptr{Cvoid}(member(j, :owned)))
    check(p, "the library's own container", member(j, :bag), Int32[4, 5, 1, 2])
    refused(p, "a unique_ptr", () -> setmember!(j, :owned, C_NULL), "it is a smart pointer")
    refused(p, "a shared_ptr", () -> setmember!(j, :shared, member(j, :owned)), "it is a smart pointer")
    refused(p, "a mutex", () -> setmember!(j, :lock, member(j, :lock)), "does not copy one as its bytes")
    refused(p, "a vector of what is not copied", () -> setmember!(j, :many, []), "C++ cannot copy its elements")
    check(p, "...read in place", RepliBuild.elements(j, :many) isa AbstractVector, true)
    refused(p, "a record that is no plain data", () -> setmember!(j, :record, lib("make_record")()), "longer path")
    refused(p, "a std::function", () -> setmember!(lib("make_record")(), :hook, x -> x), "does not copy one as its bytes")
end

probe("what_nobody_may_write") do p
    f = lib("the_fixed")()
    check(p, "read", (member(f, :serial), member(f, :title), member(f, :codes), member(f, :open)), (Int32(12), "a title", Int32[1, 2], Int32[3]))
    for (n, v) in ((:serial, 1), (:title, "x"), (:codes, [1]), (:slot, C_NULL))
        refused(p, "const $n", () -> setmember!(f, n, v), "C++ declares it `const`")
    end
    refused(p, "a reference", () -> setmember!(f, :target, 1), "it is a C++ reference")
    check(p, "and what it refers to", Int(lib("fixed_target")()), 5)
    setmember!(f, :open, [7, 8])
    check(p, "the one that may be", member(f, :open), Int32[7, 8])
    h = lib("the_holds_fixed")()
    refused(p, "a struct with a const member", () -> setmember!(h, :pair, member(h, :pair)), "it holds a `const` member")
    check(p, "read whole", (member(h, :pair).b, member(h, :pair, :a)), (Int32(2), Int32(1)))
    setmember!(h, :pair, :b, 20)
    check(p, "its other member", member(h, :pair, :b), Int32(20))
    refused(p, "the const one", () -> setmember!(h, :pair, :a, 20), "C++ declares it `const`")
end

probe("types_held_as_bytes") do p
    q = lib("the_packed")()
    check(p, "a packed record", (member(q, :n), member(q, :s), member(q, :ns), member(q, :v), member(q, :v, :z), member(q, :m)),
          (Int32(77), "packed", Int32[4, 5], M.Vec3(1, 2, 3), 3.0f0, Mode(3)))
    setmember!(q, :n, 78); setmember!(q, :s, LONG); setmember!(q, :ns, [9]); setmember!(q, :v, :y, 8); setmember!(q, :m, Mode(0))
    check(p, "written", lib("describe_packed")(), "c 78 $LONG 8 [9] 0")
    b = lib("the_bits")()
    check(p, "beside bitfields", (member(b, :n), member(b, :ns)), (Int32(8), Int32[1, 2]))
    setmember!(b, :n, 9); setmember!(b, :ns, [3])
    check(p, "written", lib("describe_bits")(), "5 17 9 [3]")
    w = M.Widget()                                       # calls `create_widget`
    check(p, "a factory class's object", (member(w, :n), member(w, :title), member(w, :sizes)), (Int32(2), "a widget", Dict{String,Int32}("w" => 3)))
    setmember!(w, :title, "t"); setmember!(w, :sizes, Dict("q" => 1)); setmember!(w, :n, 4)
    check(p, "written", lib("describe_widget")(w), "4 t [q=1]")
end

probe("plain_data_alone") do p
    q = lib("the_plain")()
    check(p, "read", (member(q, :a), member(q, :v), member(q, :m)), (Int32(1), M.Vec3(1, 2, 3), Mode(3)))
    setmember!(q, :a, 2); setmember!(q, :v, M.Vec3(4, 5, 6)); setmember!(q, :m, Mode(7)); setmember!(q, :v, :x, 0.5)
    check(p, "written", lib("describe_plain")(), "2 0.5,5,6 7 plain")
end

probe("the_address_of_a_member") do p
    memberptr = RepliBuild.memberptr
    a = lib("the_assembly")()
    same(what, x, T) = (x isa Ptr{T} && x != C_NULL) || push!(p, "$what: a $(typeof(x)), want Ptr{$T}")
    # A member object is given to a function, a reference and its own methods.
    q = memberptr(a, :main)
    same("a class", q, M.Part)
    check(p, "given on", (Int(lib("part_id")(q)), Int(lib("part_number")(q)), Int(M.lib_Part_id(q)), member(q, :label)), (31, 31, 31, "main"))
    setmember!(q, :number, 41)
    check(p, "it is the object itself", member(a, :main, :number), Int32(41))
    s = memberptr(a, :spares)
    same("an array, its first", s, M.Part)
    check(p, "its elements", (Int(lib("part_id")(s)), Int(lib("part_id")(s + sizeof(M.Part)))), (32, 33))
    # What a reference refers to, never the reference's own bytes.
    c = memberptr(a, :chosen)
    same("a reference", c, M.Part)
    check(p, "what it refers to", (c == s + sizeof(M.Part), Int(lib("part_id")(c)), memberptr(a, :fixed) == q), (true, 33, true))
    k = memberptr(a, :counter)
    same("a reference to a number", k, Cint)
    check(p, "the number", (unsafe_load(k), k == memberptr(a, :k)), (Int32(1), true))
    # Where the wrapper has no struct for it, an address all the same.
    t = memberptr(a, :title)
    same("a string", t, Cvoid)
    lib("append_to")(t, "!")
    check(p, "a string written by C++", (member(a, :title), Int(lib("text_length")(t))), ("a title!", 8))
    check(p, "an atomic", (Int(lib("tick")(memberptr(a, :ticks))), member(a, :ticks)), (1, Int32(1)))
    same("an array of arrays, its first number", memberptr(a, :grid), Cint)
    check(p, "a plain array", unsafe_load(memberptr(a, :grid), 5), Int32(5))
    # By a path, from each holder of an object, held as fields or as bytes.
    r = memberptr(a, :record, :middle, :inner)
    same("a path", r, M.Inner)
    check(p, "of it", member(r, :text), "deep")
    check(p, "of the library's record", occursin("k=1 text=deep", describe(memberptr(a, :record))), true)
    h = lib("make_record")()
    GC.@preserve h begin
        same("a held object's", memberptr(h, :at), M.Vec3)
        check(p, "its bytes are the object's", unsafe_load(memberptr(h, :at, :y)), 2.0f0)
        check(p, "a Ref of it", memberptr(Ref(h), :id) == memberptr(h, :id), true)
    end
    m = M.ManagedRecord()
    GC.@preserve m begin
        setmember!(m, :id, 5)
        check(p, "a Managed object's", unsafe_load(memberptr(m, :id)), Int32(5))
    end
    j = memberptr(lib("the_job")(), :record)
    same("in one C++ does not copy", j, M.Record)
    packed = lib("the_packed")()
    check(p, "a packed record's", unsafe_load(memberptr(packed, :v)), member(packed, :v))
    # Refused.
    refused(p, "a copied struct", () -> memberptr(h[], :at), "is a copy of a C++ object's bytes")
    refused(p, "a bitfield", () -> memberptr(lib("the_bits")(), :low), "a bitfield")
    refused(p, "through a container", () -> memberptr(a, :codes, :x), "a path goes on only through a record")
    refused(p, "through a reference", () -> memberptr(a, :chosen, :number), "a path goes on only through a record")
    refused(p, "no such member", () -> memberptr(a, :nothing_here), "no field of that name")
    refused(p, "no name", () -> memberptr(a), "name the member")
    refused(p, "a null pointer", () -> memberptr(Ptr{M.Record}(C_NULL), :id), "null")
    RepliBuild.release!(h)
    refused(p, "a released object", () -> memberptr(h, :id), "was released")
end

probe("ended_once") do p
    collected()
    r = lib("make_record")()
    value = [lib("make_part")(1, "one"), lib("make_part")(2, "two"), lib("make_part")(3, "three")]
    setmember!(r, :parts, value)
    before = live()
    for _ in 1:10_000
        setmember!(r, :parts, value)
    end
    after = live()
    check(p, "10,000 writes end what they replace", after[1] - before[1], after[2] - before[2])
    after[1] - before[1] >= 30_000 || push!(p, "only $(after[1] - before[1]) were made")
    for _ in 1:100
        r.parts
    end
    collected()
    later = live()
    check(p, "copies read are ended", later[1] - after[1], later[2] - after[2])
    says(p, "and it holds three", r, "parts=[1:one 2:two 3:three]")
    foreach(RepliBuild.release!, value)
    RepliBuild.release!(r)
end

probe("no_growth") do p
    r = lib("make_record")()
    big = Dict("key number $i" => i for i in 1:200)
    texts = fill(LONG, 100)
    write_all() = (setmember!(r, :attrs, big); setmember!(r, :words, texts); setmember!(r, :name, LONG); setmember!(r, :numbers, 1:1000); nothing)
    rss() = parse(Int, split(read("/proc/self/statm", String))[2]) * 4096
    # The process grows once, by some 30 MB, while the first rounds warm it up.
    foreach(_ -> write_all(), 1:3000)
    collected()
    a = rss()
    foreach(_ -> write_all(), 1:3000)
    collected()
    grown = rss() - a
    grown < 40_000_000 || push!(p, "3,000 rounds of writes grew the process by $grown bytes")
end

println("PROBE_DONE")
