# Subprocess probe for test_text_views_live.jl: text every way but `const
# char*`, called from Julia through the wrapper of text_views_test. A view
# built wrong is a read through a bad pointer, so this runs in a child. Prints
# one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_text.jl <wrapper_path> [jit|aot]

using RepliBuild

wrapper = ARGS[1]
mode = length(ARGS) >= 2 ? ARGS[2] : "jit"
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
raised(f) = try f(); nothing catch e; e end
# A function whose return type names std::string has libstdc++'s ABI tag in
# its symbol, and in its Julia name; libc++ has no tag.
lib(name) = getfield(M, isdefined(M, Symbol("txt_", name)) ? Symbol("txt_", name) : Symbol("txt_", name, "_abi_cxx11"))
has(name) = isdefined(M, Symbol("txt_", name)) || isdefined(M, Symbol("txt_", name, "_abi_cxx11"))

if mode == "aot"
    # Every thunk is an address resolved at load: these calls go through the
    # thunks library the wrap compiled, not through the JIT.
    probe("aot_thunks_resolved") do p
        slots = M._THUNK_SLOTS
        unresolved = [sym for (slot, sym) in slots if slot[] == C_NULL]
        isempty(unresolved) || push!(p, "unresolved: $(first(unresolved, 3))")
        any(s -> occursin("view_length", s[2]), slots) || push!(p, "no slot for view_length")
    end
end

const LONG = "a text much longer than the buffer a short string keeps inside itself"
# The wrapper's struct for the standard view of `char`, found by what it is.
const SV = getfield(M, only(n for n in names(M; all = true)
                            if startswith(String(n), "basic_string_view_char") && getfield(M, n) isa DataType))
# One built the way the manual had it before: a pointer and a length, by field type.
view_of(s::String) = SV((T <: Ptr ? Base.unsafe_convert(T, pointer(s)) : T(sizeof(s)) for T in fieldtypes(SV))...)

probe("a_view_by_value") do p
    check(p, "a String", M.txt_view_length("hello"), 5)
    check(p, "empty", M.txt_view_length(""), 0)
    check(p, "long", M.txt_view_length(LONG), sizeof(LONG))
    # A view carries its length: a NUL is a character, and no NUL is needed.
    check(p, "a NUL inside", M.txt_view_length("a\0b\0c"), 5)
    check(p, "a SubString", M.txt_view_length(SubString("hello world", 1, 5)), 5)
    check(p, "not UTF-8", M.txt_view_length("\xff\xfe\xfd"), 3)
    check(p, "multi-byte", M.txt_view_length("héllo"), 6)
    # The characters arrive, and what comes back is a String.
    up = lib("view_upper")
    check(p, "the characters", (up("mixed Case 12"), typeof(up("x"))), ("MIXED CASE 12", String))
    check(p, "a NUL goes through", up("a\0b"), "A\0B")
    check(p, "long, both ways", up(LONG), uppercase(LONG))
    # A function C++ declares noexcept takes one the same way.
    check(p, "noexcept", M.txt_view_length_quiet("quiet"), 5)
    # The view points at the Julia string's own bytes: nothing is copied.
    s = "the same bytes"
    check(p, "no copy", GC.@preserve(s, pointer(M.txt_view_data_ptr(s)) == pointer(s)), true)
    # The struct still passes where it did.
    t = "built by hand"
    check(p, "the struct", GC.@preserve(t, M.txt_view_length(view_of(t))), sizeof(t))
    # Many calls, with collections between: each view is held for its call.
    ok = true
    for i in 1:2000
        ok &= M.txt_view_length("x"^(i % 97)) == i % 97
        i % 500 == 0 && GC.gc()
    end
    check(p, "2000 calls", ok, true)
end

probe("a_view_by_reference") do p
    check(p, "a String", M.txt_view_count("banana", 'a' % Int), 3)
    check(p, "empty", M.txt_view_count("", 'a' % Int), 0)
    check(p, "a NUL inside", M.txt_view_count("a\0a\0", 0), 2)
    # A Ref of the struct still passes where it did.
    t = "anagram"
    check(p, "a Ref of the struct", GC.@preserve(t, M.txt_view_count(Ref(view_of(t)), 'a' % Int)), 3)
    # Two views in one call, a scalar between them.
    check(p, "two in one call", M.txt_view_sum("AB", 7, "C"), 65 + 66 + 7 + 1000 * 67)
end

probe("the_librarys_own_view") do p
    # Known by what it has, not by its name.
    check(p, "by value", M.txt_own_view_length("four"), 4)
    check(p, "by reference", M.txt_own_view_first("Zed"), Int('Z'))
    check(p, "empty", (M.txt_own_view_length(""), M.txt_own_view_first("")), (0, -1))
    check(p, "a NUL inside", M.txt_own_view_length("a\0b"), 3)
end

probe("not_a_view") do p
    # Same members, no view: a String is refused, in Julia, before any call.
    for (what, f) in (("a record of a pointer and a number", () -> M.txt_entry_hash("key")),
                      ("a view of bytes that are not char", () -> M.txt_bytes_length("bytes")))
        e = raised(f)
        e isa MethodError || push!(p, "$what: got $(repr(e))")
    end
    # A class that owns its characters and a view of wide ones are text of another
    # kind (test_text_positions_live.jl): a String is built into one.
    check(p, "a class that owns its characters", M.txt_owner_length("owned"), 5)
    check(p, "a view of wide characters", M.txt_wide_length("widé"), 4)
    # ...and the record still takes what it took.
    k = "key"
    E = M.Entry
    check(p, "the record", GC.@preserve(k, M.txt_entry_hash(E((T <: Ptr ? Base.unsafe_convert(T, pointer(k)) : T(40) for T in fieldtypes(E))...))), 43)
end

probe("a_c_string_beside_a_view") do p
    # Two C++ functions of one name that both take text: a Julia string goes
    # where it went before there were views, to the C string, and is never
    # ambiguous between the two. The view takes its own struct.
    check(p, "a String", M.txt_kind_of("abc"), 1)
    check(p, "a SubString", M.txt_kind_of(SubString("abcdef", 1, 3)), 1)
    s = "abc"
    check(p, "a pointer", GC.@preserve(s, M.txt_kind_of(pointer(s))), 1)
    check(p, "a Cstring", GC.@preserve(s, M.txt_kind_of(Base.unsafe_convert(Cstring, s))), 1)
    check(p, "the view's struct", GC.@preserve(s, M.txt_kind_of(view_of(s))), 2 + 3)
    # Three of one name, an enum among them: the same, and no ambiguity.
    check(p, "three overloads, a String", M.txt_pick("abc"), 10)
    check(p, "three overloads, the enum", M.txt_pick(M.Second), 21)
    check(p, "three overloads, the view", GC.@preserve(s, M.txt_pick(view_of(s))), 30 + 3)
end

probe("a_string_with_its_own_allocator") do p
    before = M.txt_live_blocks()
    check(p, "by const reference", M.txt_own_length("twelve chars"), 12)
    check(p, "long", M.txt_own_length(LONG), sizeof(LONG))
    check(p, "empty", (M.txt_own_length(""), M.txt_own_first("")), (0, -1))
    check(p, "a NUL inside", M.txt_own_length("a\0b"), 3)
    check(p, "the characters", M.txt_own_first("Q"), Int('Q'))
    # Each string built for a call was ended: the allocator has its blocks back.
    check(p, "ended after the call", M.txt_live_blocks(), before)
    # By value in, by value out: a String both ways.
    twice = lib("own_twice")
    check(p, "by value, and returned", (twice("ab"), typeof(twice("ab"))), ("abab", String))
    check(p, "long, by value", twice(LONG), LONG * LONG)
    for _ in 1:200
        twice(LONG)
    end
    GC.gc(); GC.gc()
    check(p, "ended after 200 calls", M.txt_live_blocks(), before)
end

probe("a_reference_to_a_string") do p
    n = M.txt_shared_named()
    name = lib("Named_name")
    check(p, "read as a String", (name(n), typeof(name(n))), ("the shared one", String))
    # Read where the library keeps it, each time: a change is seen.
    M.txt_Named_rename(n, LONG)
    check(p, "after a change, long", name(n), LONG)
    M.txt_Named_rename(n, "")
    check(p, "empty", name(n), "")
    M.txt_Named_rename(n, "\xff\0\xfe")
    check(p, "not UTF-8, a NUL inside", name(n), "\xff\0\xfe")
    M.txt_Named_rename(n, "short")
    # The String is a copy: a later change does not reach it.
    kept = name(n)
    M.txt_Named_rename(n, "another")
    check(p, "a copy", (kept, name(n)), ("short", "another"))
    # A member declared noexcept reads the same way.
    check(p, "noexcept", lib("Named_name_quiet")(n), "another")
    # The address is still there, and is the library's own object.
    ptr = getfield(M, Symbol(nameof(name), "_ptr"))
    a = ptr(n)
    check(p, "the address", (a isa Ptr, a == lib("Named_name_address")(n)), (true, true))
    # ...which goes back where a string is taken.
    M.txt_Named_rename(n, "via the address")
    check(p, "the address, read by hand", name(n), "via the address")
    # A free function, and a string with its own allocator.
    check(p, "a free function", lib("greeting")(), "hello from the library, in more characters than a short string holds")
    check(p, "its own allocator", lib("Named_tag")(n), "a tag that is longer than the short buffer of a string")
    check(p, "a wide one", lib("Named_wide")(n), "wide")
    # Not text: a reference the caller may write through, a pointer.
    for f in ("Named_name_writable", "Named_name_address")
        r = lib(f)(n)
        r isa Ptr || push!(p, "$f: got a $(typeof(r))")
    end
end

println("PROBE_DONE")
