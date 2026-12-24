# Subprocess probe for test_containers_live.jl: Julia collections where C++ takes
# and returns containers, called through the wrapper of containers_test. A
# container built or read wrong is a read through a bad pointer, so this runs in a
# child. Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_containers.jl <wrapper_path> [jit|aot]

using RepliBuild

wrapper = ARGS[1]
mode = length(ARGS) >= 2 ? ARGS[2] : "jit"
const M = include(wrapper)
const Owned = RepliBuild.CxxObjects.Owned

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
# A function whose signature names std::string has libstdc++'s ABI tag.
function lib(name)
    s = Symbol("lib_", name)
    isdefined(M, s) && return getfield(M, s)
    m = match(r"^(.*?)(_held|_ptr)?$", name)
    return getfield(M, Symbol("lib_", m.captures[1], "_abi_cxx11", something(m.captures[2], "")))
end
record() = lib("record")()
# What a call returned, and what the function wrote down that it received.
seen(name, args...) = (r = lib(name)(args...); (Int(r), record()))
live() = Int(lib("live_tags")())
const LONG = "a name longer than a short string's own buffer"
const Color = M.Color
const (Red, Green, Blue) = (Color(0), Color(5), Color(-2))

if mode == "aot"
    probe("aot_thunks_resolved") do p
        unresolved = [sym for (slot, sym) in M._THUNK_SLOTS if slot[] == C_NULL]
        isempty(unresolved) || push!(p, "unresolved: $(first(unresolved, 3))")
        any(s -> occursin("take_ages", s[2]), M._THUNK_SLOTS) || push!(p, "no slot for take_ages")
    end
end

probe("maps_returned") do p
    ages = Dict{String,Int32}("ann" => 31, "bob" => 7, LONG => -1)
    check(p, "by value", lib("make_ages")(), ages)
    check(p, "by const&", lib("kept_ages")(), ages)
    check(p, "an unordered one", lib("make_names")(40), Dict{Int32,String}(i => "n$i" for i in 0:39))
    check(p, "an empty one", lib("make_names")(0), Dict{Int32,String}())
    check(p, "enum keys", lib("make_weights")(), Dict{Color,Float64}(Green => 0.5, Blue => 2.0))
    check(p, "of vectors", lib("make_scores")(), Dict{String,Vector{Int32}}("a" => [1, 2, 3], "b" => []))
    check(p, "three deep", lib("make_deep")(),
          Dict{String,Dict{Int32,Vector{String}}}("x" => Dict(1 => ["p", LONG], 2 => []), "y" => Dict()))
    check(p, "a multimap, in order", lib("make_multi")(), Pair{Int32,String}[1 => "first", 2 => "second", 2 => "again"])
    check(p, "the library's own", lib("make_table")(), Dict{String,Int32}("one" => 1, "two" => 2))
end

probe("maps_given") do p
    check(p, "a Dict", seen("take_ages", Dict("b" => 2, "a" => 1)), (2, "ages [\"a\":1 \"b\":2]"))
    check(p, "a long key", seen("take_ages", Dict(LONG => 1)), (1, "ages [\"$LONG\":1]"))
    check(p, "a NUL inside", seen("take_ages", Dict("a\0b" => 1)), (1, "ages [\"a\0b\":1]"))
    check(p, "an empty one", seen("take_ages", Dict{String,Int}()), (0, "ages []"))
    check(p, "pairs", seen("take_ages", ["b" => 2, "a" => 1]), (2, "ages [\"a\":1 \"b\":2]"))
    check(p, "a generator", seen("take_ages", (string(c) => i for (i, c) in enumerate("ab"))), (2, "ages [\"a\":1 \"b\":2]"))
    check(p, "a Ref of one", seen("take_ages", Ref(Dict("r" => 1))), (1, "ages [\"r\":1]"))
    check(p, "by value", seen("take_ages_value", Dict("a" => 1)), (2, "ages by value [\"a\":1 \"extra\":1]"))
    check(p, "by &&", seen("take_ages_rvalue", Dict("a" => 1)), (1, "ages moved [\"a\":1]"))
    check(p, "a noexcept function", Int(lib("quiet_ages")(Dict("a" => 1, "b" => 2))), 2)
    check(p, "an unordered one", seen("take_names", Dict(2 => "two", 1 => "one")), (2, "names [1:\"one\" 2:\"two\"]"))
    check(p, "enum keys", (lib("take_weights")(Dict(Green => 1.5, Blue => 1)), record()), (2.5, "weights [c-2:1 c5:1.5]"))
    check(p, "integers for an enum", (lib("take_weights")(Dict(5 => 1.5)), record()), (1.5, "weights [c5:1.5]"))
    check(p, "of vectors", seen("take_scores", Dict("a" => [1, 2], "b" => Int[], "c" => 3:4)), (3, "scores [\"a\":[1 2] \"b\":[] \"c\":[3 4]]"))
    check(p, "three deep", seen("take_deep", Dict("x" => Dict(1 => ["p", "q"]), "y" => Dict{Int,Vector{String}}())),
          (2, "deep [\"x\":[1:[\"p\" \"q\"]] \"y\":[]]"))
    check(p, "a multimap", seen("take_multi", [2 => "b", 1 => "a", 2 => "c", 2 => "c"]), (4, "multi [1:\"a\" 2:\"b\" 2:\"c\" 2:\"c\"]"))
    check(p, "a multimap from a Dict", seen("take_multi", Dict(1 => "a")), (1, "multi [1:\"a\"]"))
    check(p, "the library's own", seen("take_table", Dict("k" => 4)), (1, "table [\"k\":4]"))
    # What each held before still passes, and is not copied.
    held = lib("make_ages_held")()
    check(p, "a held object", seen("take_ages", held), (3, "ages [\"$LONG\":-1 \"ann\":31 \"bob\":7]"))
    check(p, "a held object by value", seen("take_ages_value", held)[1], 4)
    check(p, "a pointer", seen("take_ages", lib("kept_ages_ptr")())[1], 3)
    e = raised(() -> lib("take_ages")(Dict("a" => 3_000_000_000)))
    e isa InexactError || push!(p, "a value that does not fit: $(repr(e))")
    e = raised(() -> lib("take_ages")(Dict(:a => 1)))
    e isa ArgumentError || push!(p, "a key that is no string: $(repr(e))")
    e = raised(() -> lib("take_ages")(5))
    e isa Union{MethodError,ArgumentError} || push!(p, "no collection: $(repr(e))")
end

probe("maps_written") do p
    d = Dict{String,Int32}("ann" => 1, "x" => 2)
    lib("grow_ages")(d)
    check(p, "a Dict of the elements' types", d, Dict{String,Int32}("x" => 2, "zed" => 26))
    d = Dict{String,Int}("ann" => 1, "x" => 2)
    lib("grow_ages")(d)
    check(p, "a Dict of other types", d, Dict{String,Int}("x" => 2, "zed" => 26))
    d = Dict{String,Int32}("boom" => 1)
    e = raised(() -> lib("grow_ages")(d))
    e isa Exception || push!(p, "it did not throw")
    check(p, "after a throw it is as it was", d, Dict{String,Int32}("boom" => 1))
    v = Pair{Int,String}[1 => "one"]
    lib("grow_multi")(v)
    check(p, "a multimap", v, Pair{Int,String}[1 => "one", 9 => "nine", 9 => "nine too"])
    e = raised(() -> lib("grow_ages")(["a" => 1]))
    (e isa ArgumentError && occursin("`Dict`", e.msg)) || push!(p, "pairs cannot be written back: $(repr(e))")
    held = lib("make_ages_held")()
    (odd, even) = (Set{Int}(), Int32[])
    check(p, "a return beside two written", lib("split")([1, 2, 3, 4, 5], odd, even), Dict{String,Int32}("even" => 2, "odd" => 3))
    check(p, "and the two", (odd, even), (Set([1, 3, 5]), Int32[2, 4]))
    lib("grow_ages")(held)
    check(p, "a held object is written where it is", seen("take_ages", held), (3, "ages [\"$LONG\":-1 \"bob\":7 \"zed\":26]"))
end

probe("sets") do p
    check(p, "by value", lib("make_words")(), Set(["pear", "fig", LONG]))
    check(p, "by const&", lib("kept_words")(), Set(["pear", "fig", LONG]))
    check(p, "an unordered one", lib("make_bag")(5), Set{Int32}([0, 1, 4, 9, 16]))
    check(p, "an empty one", lib("make_bag")(0), Set{Int32}())
    check(p, "a multiset, in order", lib("make_counts")(), Int32[1, 2, 3, 3])
    check(p, "the library's own", lib("make_ids")(3), Set{Int32}([1, 2, 3]))
    check(p, "a Set", seen("take_words", Set(["b", "a"])), (2, "words [\"a\" \"b\"]"))
    check(p, "a vector with equal ones", seen("take_words", ["b", "a", "b"]), (2, "words [\"a\" \"b\"]"))
    check(p, "by value", seen("take_bag", Set([3, 1])), (2, "bag [1 3]"))
    check(p, "a range", seen("take_bag", 1:3), (3, "bag [1 2 3]"))
    check(p, "a tuple", seen("take_bag", (2, 1)), (2, "bag [1 2]"))
    check(p, "a multiset", seen("take_counts", [3, 1, 3]), (3, "counts [1 3 3]"))
    check(p, "the library's own given", seen("take_ids", Set([5, 4])), (2, "ids [4 5]"))
    s = Set(["fig", "old"])
    lib("grow_words")(s)
    check(p, "written", s, Set(["new", "old"]))
    # (Two Julia values C++ holds equal: refused before the call.)
    e = raised(() -> lib("take_weights")([0.0]))
    e isa ArgumentError || push!(p, "no pairs: $(repr(e))")
end

probe("equal_to_the_library") do p
    check(p, "a set the library orders", lib("make_titles")(), Set(["One", "Two"]))
    check(p, "given", seen("take_titles", Set(["b", "A"])), (2, "titles [\"A\" \"b\"]"))
    # Two Julia strings that are one to the library: it is asked how many it holds.
    lib("take_titles")(Set(["kept"]))
    e = raised(() -> lib("take_titles")(Set(["a", "A"])))
    (e isa ArgumentError && occursin("equal to C++", e.msg)) || push!(p, "two equal ones: $(repr(e))")
    check(p, "and the function was not called", record(), "titles [\"kept\"]")
end

probe("sequences") do p
    check(p, "a deque", lib("make_queue")(3), Int32[2, 1, 0])
    check(p, "a long deque", lib("make_queue")(1000), Int32[999-i for i in 0:999])
    check(p, "a list of strings", lib("make_lines")(), ["one", "", LONG])
    check(p, "a forward_list", lib("make_chain")(), [1.5, 2.5, -3.0])
    check(p, "a vector", seen("take_queue", [3, 1]), (2, "queue [3 1]"))
    check(p, "a range", seen("take_queue", 1:3), (3, "queue [1 2 3]"))
    check(p, "a generator", seen("take_queue", (i^2 for i in 1:3)), (3, "queue [1 4 9]"))
    check(p, "strings", seen("take_lines", ["a", LONG, ""]), (3, "lines [\"a\" \"$LONG\" \"\"]"))
    check(p, "a forward_list keeps the order", (lib("take_chain")([1, 2.5]), record()), (3.5, "chain [1 2.5]"))
    q = [1, 2]
    lib("grow_queue")(q)
    check(p, "written", q, [100, 1, 2, 200])
    e = raised(() -> lib("grow_queue")(1:3))
    e isa ArgumentError || push!(p, "a range cannot be written back: $(repr(e))")
    check(p, "pairs", lib("make_pairs")(), Pair{String,Int32}["k" => 1, LONG => 2, "k" => 3])
    check(p, "pairs given", seen("take_pairs", ["a" => 1, ("b", 2)]), (2, "pairs [\"a\":1 \"b\":2]"))
    check(p, "tuples", lib("make_triples")(), Tuple{Int32,String,Float64}[(1, "a", 0.5), (2, LONG, -1.0)])
    check(p, "tuples given", seen("take_triples", [(1, "a", 0.5)]), (1, "triples [<1;\"a\";0.5;>]"))
    lone = lib("lone_pair")()
    (lone.first == 4 && lone.second == 0.25) || push!(p, "a pair by itself is its struct: $(repr(lone))")
end

probe("enum_elements_of_a_vector") do p
    check(p, "returned", lib("make_colors")(), Color[Blue, Red, Green])
    check(p, "enumerators", seen("take_colors", [Green, Blue]), (2, "colors [c5 c-2]"))
    check(p, "integers", seen("take_colors", [5, -2]), (2, "colors [c5 c-2]"))
    check(p, "Int32s", seen("take_colors", Int32[5, -2]), (2, "colors [c5 c-2]"))
    v = [Red, Green]
    lib("turn_colors")(v)
    check(p, "written", v, [Green, Red])
    v = Int32[0, 5]
    lib("turn_colors")(v)
    check(p, "written as integers", v, Int32[5, 0])
end

probe("objects") do p
    before = live()
    tags = lib("make_tags")(3)
    check(p, "how many", length(tags), 3)
    tags isa Vector{Owned{M.Tag}} || tags isa Vector{<:Owned} || push!(p, "a vector of held copies: $(typeof(tags))")
    check(p, "their values", Int[lib("tag_n")(t) for t in tags], [1, 2, 3])
    all(t -> Bool(lib("tag_in_place")(t)), tags) || push!(p, "a copy is not where it was made")
    check(p, "alive", live() - before, 3)
    check(p, "given back", seen("take_tags", tags), (3, "tags [t1 t2 t3]"))
    check(p, "by value", seen("take_tags_value", tags), (3, "tags by value [t1 t2 t3]"))
    check(p, "none left behind", live() - before, 3)
    one = lib("make_tag")(9)
    check(p, "one made by itself", seen("take_tags", [one, tags[2]]), (2, "tags [t9 t2]"))
    check(p, "moved in", seen("take_tags", [RepliBuild.move(one)]), (1, "tags [t9]"))
    RepliBuild.isalive(one) && push!(p, "a moved object is spent")
    check(p, "still three", live() - before, 3)
    e = raised(() -> lib("throw_tags")(tags))
    e isa Exception && occursin("no tags", sprint(showerror, e)) || push!(p, "it did not throw: $(repr(e))")
    check(p, "the throwing function got them", record(), "throwing [t1 t2 t3]")
    check(p, "after a throw", live() - before, 3)
    e = raised(() -> lib("throw_making")(4))
    e isa Exception || push!(p, "making did not throw")
    check(p, "after a throw while making", live() - before, 3)
    # A later element that cannot be made: the ones before it are ended.
    bad = lib("make_tag")(13)
    e = raised(() -> lib("take_tags")([tags[1], tags[2], bad]))
    e isa Exception || push!(p, "copying the thirteenth did not throw")
    check(p, "after an element that threw", live() - before, 4)
    e = raised(() -> lib("take_tags")(Any[tags[1], "no tag"]))
    e isa Exception || push!(p, "a string is no tag")
    check(p, "after an element of another type", live() - before, 4)
    RepliBuild.release!(bad)
    grown = copy(tags)
    lib("grow_tags")(grown)
    check(p, "written", Int[lib("tag_n")(t) for t in grown], [1, 2, 3, 77])
    foreach(RepliBuild.release!, grown)
    check(p, "kept ones are copies", Int[lib("tag_n")(t) for t in lib("kept_tags")()], [1, 2])
    m = lib("make_tag_map")()
    check(p, "in a map", sort!([k => Int(lib("tag_n")(t)) for (k, t) in m]), ["a" => 1, "b" => 2])
    check(p, "a map given back", seen("take_tag_map", m), (2, "tag map [\"a\":t1 \"b\":t2]"))
    pts = lib("make_points")(3)
    check(p, "smart pointers", (lib("take_points")(pts), record()), (1.5, "points [0/0 1/0.5 2/1]"))
end

probe("every_object_ended_once") do p
    GC.gc(); GC.gc()
    kept = 2                                   # `kept_tags`' own two
    start = live()
    for _ in 1:200
        v = lib("make_tags")(5)
        lib("take_tags")(v)
        foreach(RepliBuild.release!, v)
        foreach(RepliBuild.release!, values(lib("make_tag_map")()))
        t = lib("maybe_tag")(1)
        lib("take_maybe_tag")(t)
        RepliBuild.release!(t)
        RepliBuild.release!(lib("make_any")(7))
    end
    check(p, "released", live(), start)
    (function () for _ in 1:200; lib("make_tags")(5); end end)()
    GC.gc(); GC.gc()
    live() <= start + 5 || push!(p, "collected: $(live()) alive, $start before")
    kept <= live() || push!(p, "the library's own were ended")
end

probe("optionals") do p
    check(p, "a value", lib("maybe_int")(3), Int32(3))
    check(p, "none", lib("maybe_int")(0), nothing)
    check(p, "given", seen("take_maybe_int", 5), (1, "maybe int 5"))
    check(p, "nothing given", seen("take_maybe_int", nothing), (0, "maybe int nothing"))
    check(p, "by const&", seen("take_maybe_int_ref", 6), (1, "maybe int ref 6"))
    check(p, "nothing by const&", seen("take_maybe_int_ref", nothing), (0, "maybe int ref nothing"))
    check(p, "a Ref of what was returned", seen("take_maybe_int_ref", Ref(lib("maybe_int")(3))), (1, "maybe int ref 3"))
    check(p, "a Ref of nothing", seen("take_maybe_int_ref", Ref(lib("maybe_int")(0))), (0, "maybe int ref nothing"))
    check(p, "a Ref of the struct", seen("take_maybe_int_ref", Ref(lib("maybe_int_held")(3))), (1, "maybe int ref 3"))
    # What has an address and is no optional was refused, and is.
    for x in (Ref(2.5), Ptr{Cvoid}(8), Ptr{Float64}(8), Ref(UInt8(1) => 2), 2.5)
        raised(() -> lib("take_maybe_int_ref")(x)) isa Union{ArgumentError,InexactError} || push!(p, "$(typeof(x)) passed as an optional")
    end
    check(p, "the struct it was", seen("take_maybe_int", lib("maybe_int_held")(8)), (1, "maybe int 8"))
    check(p, "a string", lib("maybe_text")(40), "x"^40)
    check(p, "no string", lib("maybe_text")(0), nothing)
    check(p, "a string given", seen("take_maybe_text", LONG), (1, "maybe text \"$LONG\""))
    check(p, "a string by value", seen("take_maybe_text_value", "hi"), (1, "maybe text value \"hi\""))
    check(p, "nothing by value", seen("take_maybe_text_value", nothing), (0, "maybe text value nothing"))
    check(p, "a held one", seen("take_maybe_text_value", lib("maybe_text_held")(3)), (1, "maybe text value \"xxx\""))
    r = Ref{Union{Nothing,String}}(nothing)
    lib("set_maybe_text")(r)
    check(p, "written", r[], "set")
    lib("set_maybe_text")(r)
    check(p, "emptied", r[], nothing)
    e = raised(() -> lib("set_maybe_text")("x"))
    (e isa ArgumentError && occursin("Ref", e.msg)) || push!(p, "a string cannot be written back: $(repr(e))")
    before = live()
    t = lib("maybe_tag")(4)
    check(p, "an object", Int(lib("tag_n")(t)), 4)
    check(p, "no object", lib("maybe_tag")(0), nothing)
    check(p, "an object given", seen("take_maybe_tag", t), (1, "maybe tag t4"))
    check(p, "one alive", live() - before, 1)
    RepliBuild.release!(t)
    check(p, "a vector", lib("maybe_list")(2), Int32[4, 4])
    check(p, "an empty vector is not nothing", lib("maybe_list")(0), Int32[])
    check(p, "no vector", lib("maybe_list")(-1), nothing)
    check(p, "a vector given", seen("take_maybe_list", [1, 2]), (1, "maybe list [1 2]"))
    check(p, "the library's own", lib("maybe_own")(3), 1.5)
    check(p, "the library's own, empty", lib("maybe_own")(0), nothing)
    check(p, "the library's own given", (lib("take_maybe_own")(2), record()), (2.0, "maybe own 2"))
    check(p, "the library's own given nothing", (lib("take_maybe_own")(nothing), record()), (-1.0, "maybe own nothing"))
end

probe("variants") do p
    check(p, "an int", lib("make_any")(0), Int32(42))
    check(p, "a string", lib("make_any")(1), LONG)
    t = lib("make_any")(7)
    check(p, "an object", Int(lib("tag_n")(t)), 7)
    check(p, "by const&", lib("kept_any")(), "kept")
    check(p, "an int given", seen("take_any", 5), (0, "any 0=5"))
    check(p, "a string given", seen("take_any", "s"), (1, "any 1=\"s\""))
    check(p, "an object given", seen("take_any", t), (2, "any 2=t7"))
    check(p, "by value", seen("take_any_value", t), (2, "any by value 2=t7"))
    check(p, "a held one", seen("take_any_value", lib("make_any_held")(1)), (1, "any by value 1=\"$LONG\""))
    e = raised(() -> lib("take_any")(1.5))
    e isa ArgumentError || push!(p, "none of the alternatives: $(repr(e))")
    check(p, "in a vector", lib("make_cells")(), Union{Nothing,Int64,Float64,String}[nothing, 5, 2.5, "s"])
    check(p, "a vector given", seen("take_cells", ["s", 1, nothing, 2.5]), (4, "cells [3=\"s\" 1=1 0=none 2=2.5]"))
    RepliBuild.release!(t)
    check(p, "plain data by const&", (lib("take_num_ref")(1.5), record()), (1.5, "num 1=1.5"))
    r = Ref{Union{Int32,Float64}}(Int32(3))
    lib("set_num")(r)
    check(p, "written", r[], 0.5)
end

probe("assigned_over_one") do p
    # What a member of an object will be written with: the library's object is
    # still where it was, and holds the new contents.
    held = lib("make_ages_held")()
    s = only(getfield(M, n) for n in names(M; all = true) if startswith(string(n), "_RB_CTR_") && isdefined(M, n) &&
             getfield(M, n).kind === RepliBuild.CxxObjects._kind(held))
    at = RepliBuild.CxxObjects.address(held)
    GC.@preserve held RepliBuild.CxxContainers.assign!(Dict{String,Int32}, s, at, Dict("new" => 1))
    check(p, "a map", seen("take_ages", held), (1, "ages [\"new\":1]"))
    check(p, "read in place", GC.@preserve(held, RepliBuild.CxxContainers.read(Dict{String,Int32}, s, at)), Dict{String,Int32}("new" => 1))
end

probe("pairs_in_a_list") do p
    check(p, "a vector of pairs", seen("take_pair_list", ["a" => 1, LONG => 2]), (2, "pair list [\"a\":1 \"$LONG\":2]"))
    check(p, "a tuple of tuples", seen("take_pair_list", (("a", 1),)), (1, "pair list [\"a\":1]"))
    check(p, "none", seen("take_pair_list", ()), (0, "pair list []"))
    check(p, "tuples", seen("take_tuple_list", [(1, "one"), (2, "two")]), (2, "tuple list [<1;\"one\";> <2;\"two\";>]"))
end

probe("overloads") do p
    pick(x) = seen("pick", x)
    check(p, "Dict{String,Int32}", pick(Dict{String,Int32}("a" => 1)), (1, "pick map int [\"a\":1]"))
    check(p, "Dict{String,Float64}", pick(Dict("a" => 1.5)), (2, "pick map double [\"a\":1.5]"))
    check(p, "Set{Int32}", pick(Set(Int32[2, 1])), (3, "pick set [1 2]"))
    check(p, "Vector{Int32}", pick(Int32[2, 1]), (4, "pick vector [2 1]"))
    check(p, "a string", pick("s"), (6, "pick text \"s\""))
    check(p, "a number", pick(1.5), (7, "pick double 1.5"))
    choose(x) = seen("choose", x)
    check(p, "an int", choose(5), (2, "choose int 5"))
    check(p, "text", choose("t"), (3, "choose text \"t\""))
    d = Dict{Int32,Int32}(1 => 2)
    check(p, "the twin that writes", seen("reads", d), (2, "reads [1:2]"))
    check(p, "and what it wrote", d, Dict{Int32,Int32}(0 => 0, 1 => 2))
    check(p, "a vector where a pointer is taken", seen("only", [2.5]), (2, "only pointer 2.5"))
end

probe("beside_a_stream") do p
    io = IOBuffer()
    check(p, "a map printed", Int(lib("print_ages")(Dict("b" => 2, "a" => 1), io)), 2)
    check(p, "what was written", String(take!(io)), "a=1\nb=2\n")
    e = raised(() -> lib("print_ages")(Dict("a" => 1, "boom" => 2), io))
    e === nothing && push!(p, "it did not throw")
    check(p, "a throw writes nothing", String(take!(io)), "")
    # Two containers and two streams: read, written, and the caller's own set.
    (into, log) = (Set([9]), IOBuffer())
    check(p, "read", Int(lib("read_into")([2], IOBuffer("1 2 3"), into, log)), 3)
    check(p, "the set and the log", (into, String(take!(log))), (Set([9, 1, 3]), "skipped 2\n"))
    e = raised(() -> lib("read_into")([2], IOBuffer("2 13"), into, log))
    e === nothing && push!(p, "thirteen did not throw")
    check(p, "after a throw neither is written", (into, String(take!(log))), (Set([9, 1, 3]), ""))
    # A container that cannot be made is refused before the input is read.
    in = IOBuffer("4 5")
    e = raised(() -> lib("read_into")([2^40], in, into, log))
    e isa InexactError || push!(p, "an element that does not fit: $(repr(e))")
    check(p, "the input is unread", (position(in), into), (0, Set([9, 1, 3])))
    # One position of two functions: bytes are the container, an IO the stream.
    check(p, "bytes", seen("feed", UInt8['h', 'i']), (1, "feed deque hi"))
    check(p, "Cchars", seen("feed", Cchar['h', 'i']), (1, "feed deque hi"))
    check(p, "an IO", seen("feed", IOBuffer("hi")), (2, "feed stream hi"))
end

probe("a_throw") do p
    e = raised(() -> lib("always_throws")(Dict("a" => 1)))
    (e !== nothing && occursin("not this one", sprint(showerror, e))) || push!(p, "what it threw: $(repr(e))")
    check(p, "it got the map", record(), "throws [\"a\":1]")
    e = raised(() -> begin
        d = Dict{String,Int32}()
        RepliBuild.CxxContainers.distinct_outputs(d, d)
    end)
    e isa ArgumentError || push!(p, "one Dict at two outputs: $(repr(e))")
end

probe("look_alikes") do p
    lib("make_no_end")(3) isa Union{Vector,Set} && push!(p, "a begin without an end is no container")
    lib("make_once")(3) isa Union{Vector,Set} && push!(p, "an iterator that walks once is no container")
    s = lib("make_scene")("t")
    s isa Union{Vector,Set} && push!(p, "a scene is more than its elements")
    check(p, "a scene is still taken", Int(lib("scene_ids")(s)), 3)
    st = lib("make_stack")(4)
    st isa Union{Vector,Set} && push!(p, "a stack has no elements to visit")
    check(p, "a stack is still taken", Int(lib("stack_top")(st)), 3)
end

# Calls made from compiled functions, not only at top level: a pointer taken from
# something no longer rooted is right at top level and garbage here.
function compiled_rounds(n)
    total = 0
    for i in 1:n
        total += lib("take_ages")(Dict("text $i, longer than a short string's own buffer" => i))
        total += length(lib("make_deep")()["x"][1][2]) + lib("take_lines")(["a$i", LONG])
    end
    return total
end
probe("large_and_often") do p
    n = 100_000
    d = lib("make_large")(n)
    (length(d) == n && all(d[Int32(i)] == 3i for i in 0:n-1)) || push!(p, "a map of $n entries read back")
    check(p, "a map of $n given", Int(lib("sum_large")(Dict(i => 2i for i in 1:n))), sum(2 * i^2 for i in 1:n))
    check(p, "compiled", compiled_rounds(300), 300 * (1 + ncodeunits(LONG) + 2))
end

println("PROBE_DONE")
