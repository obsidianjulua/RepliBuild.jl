# The library's side of test_override_text_live.jl calls Julia functions that
# take and give text: one `PROBE <case>: PASS|FAIL …` line each.
using RepliBuild
include(ARGS[1])
const T = Ot
const CF = RepliBuild.CxxFunctions

function probe(f, name)
    r = try
        f()
    catch e
        "threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $(replace(name, r"[^A-Za-z]+" => "_")): ", r === true ? "PASS" : "FAIL $r")
    flush(stdout)
end
same(got, want) = isequal(got, want) ? true : "got $(repr(got)), wanted $(repr(want))"
thrown(f) = try
    f()
    nothing
catch e
    e
end
# Freed strings are written over: collect, and allocate many of their size.
churn() = (for _ in 1:4 GC.gc(); global junk = [string("x", i, "yyyyyyyy") for i in 1:20_000] end; CF.sweep(); nothing)
fresh(i) = string("label-", i)          # a new String at every call

# ── a const char* given back ─────────────────────────────────────────────────

greet(n) = T.ot_greet_abi_cxx11(n)
probe("a String, a SubString, a symbol's text and one that is empty") do
    texts = Any["julia", SubString("a julia b", 3, 7), string(:julia), ""]
    same([greet(T.ManagedNamed(name = () -> t)) for t in texts], ["hello julia", "hello julia", "hello julia", "hello "])
end
probe("nothing is a null pointer") do
    same(greet(T.ManagedNamed(name = () -> nothing)), "hello (null)")
end
probe("a pointer passes as it did") do
    s = "constant\0"
    same(GC.@preserve(s, greet(T.ManagedNamed(name = () -> pointer(s)))), "hello constant")
end
probe("the same text is the same address") do
    same(T.ot_same_address(T.ManagedNamed(name = () -> fresh(1))), true)
end
probe("C++ keeps the pointer") do
    n = T.ManagedNamed(name = () -> fresh(77))
    T.ot_keep_name(n)
    churn()
    foreach(_ -> greet(n), 1:100)
    GC.@preserve n same(T.ot_kept_name_abi_cxx11(), "label-77")
end
probe("two results held at once") do
    n = T.ManagedNamed(name = () -> "n", label = i -> (GC.gc(false); fresh(i)))
    same(T.ot_both_labels_abi_cxx11(n, 1, 2), "label-1,label-2")
end
probe("the class's own version") do
    same(T.ot_both_labels_abi_cxx11(T.ManagedNamed(name = () -> "n"), 1, -1), "own,(null)")
end
probe("from several threads of the library") do
    n = T.ManagedNamed(name = () -> "n", label = i -> string(i))
    same(T.ot_race_labels(n, 4, 2000), 0)
end
probe("a text with a zero byte, and what is no text, are errors") do
    a = thrown(() -> greet(T.ManagedNamed(name = () -> "a\0b")))
    b = thrown(() -> greet(T.ManagedNamed(name = () -> 5)))
    same((a isa ArgumentError && occursin("NUL", a.msg), b isa MethodError), (true, true))
end
probe("a std::function that gives a const char*") do
    same((T.ot_call_text_abi_cxx11(fresh, 3), T.ot_call_text_abi_cxx11(i -> nothing, 3)), ("label-3", "(null)"))
end
probe("a std::function the library keeps") do
    T.ot_keep_text_function(fresh)
    churn()
    r = T.ot_kept_function_labels_abi_cxx11(4, 5)
    T.ot_drop_text_function()
    churn()
    same((r, CF.alive()), ("label-4,label-5", 0))
end

println("PROBE_DONE")
