# Subprocess probe for test_text_views_back_live.jl: a view of characters C++ hands to
# Julia, returned or held by an object, read through the wrapper of text_views_back_test.
# A view read wrong, or after what it is over has ended, reads through a bad pointer, so
# this runs in a child. Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_back.jl <wrapper_path> [jit|aot]

using RepliBuild

const M = include(ARGS[1])
const MODE = length(ARGS) >= 2 ? ARGS[2] : "jit"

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
const R = RepliBuild
const LONG = "a text much longer than the buffer a short string keeps inside itself"
# The two fields of a view's struct, by their types.
by_hand(v) = (T = typeof(v); i = findfirst(t -> t <: Ptr, fieldtypes(T)); j = 3 - i;
              unsafe_string(Ptr{UInt8}(getfield(v, i)), getfield(v, j)))

if MODE == "aot"
    probe("aot_thunks_resolved") do p
        unresolved = [sym for (slot, sym) in M._THUNK_SLOTS if slot[] == C_NULL]
        isempty(unresolved) || push!(p, "unresolved: $(first(unresolved, 3))")
        any(s -> occursin("trimmed", s[2]), M._THUNK_SLOTS) || push!(p, "no slot for trimmed")
    end
end

probe("returned_by_value") do p
    check(p, "a String", (M.tvb_word(7), typeof(M.tvb_word(7))), ("word", String))
    check(p, "empty", M.tvb_word(0), "")
    check(p, "a NUL inside", M.tvb_word(1), "a\0b\0c")
    check(p, "long", M.tvb_word(2), LONG)
    check(p, "a view of nothing", M.tvb_nothing(), "")
    check(p, "noexcept", M.tvb_word_quiet(), "quiet")
    check(p, "the library's own view", (M.tvb_slice(7), M.tvb_slice(1), M.tvb_slice(0), M.tvb_slice(-1)), ("word", "a\0b\0c", "", ""))
    # What the call returned before is still there.
    check(p, "the struct", by_hand(M.tvb_word_struct(2)), LONG)
    check(p, "the own view's struct", (M.tvb_slice_struct(7) isa M.Slice, by_hand(M.tvb_slice_struct(7))), (true, "word"))
    # ...and passes where a view is taken.
    check(p, "the struct, passed on", M.tvb_trimmed(M.tvb_word_struct(2)), LONG)
end

probe("returned_by_reference") do p
    M.tvb_keep("kept, and longer than the short buffer")
    before = M.tvb_kept()
    check(p, "a String", (before, typeof(before)), ("kept, and longer than the short buffer", String))
    check(p, "noexcept", M.tvb_kept_quiet(), before)
    check(p, "the library's own view", M.tvb_kept_slice(), before)
    M.tvb_keep("changed")
    check(p, "a copy", (before, M.tvb_kept(), M.tvb_kept_slice()), ("kept, and longer than the short buffer", "changed", "changed"))
    a = M.tvb_kept_ptr()
    check(p, "the address", (a isa Ptr, a == M.tvb_kept_quiet_ptr()), (true, true))
end

probe("over_what_it_was_given") do p
    # The view is over the string the wrapper made for the call: read before that ends.
    check(p, "a view's own argument", M.tvb_trimmed("   padded   "), "padded")
    check(p, "a temporary std::string", M.tvb_after_space("first " * LONG), LONG)
    check(p, "the own view", M.tvb_own_tail("0123456789" * LONG, 10), LONG)
    ok = true
    for i in 1:3000
        s = string("x"^(i % 60 + 20), i)
        ok &= M.tvb_after_space("k " * s) == s && M.tvb_trimmed(" " * s) == s
        i % 500 == 0 && GC.gc()
    end
    check(p, "3000 calls", ok, true)
end

probe("overloads_and_names") do p
    check(p, "a view", M.tvb_label(1), "int")
    check(p, "a C string", M.tvb_label(1.0), "double")
    label = isdefined(M, :tvb_label_abi_cxx11) ? M.tvb_label_abi_cxx11 : M.tvb_label
    check(p, "a std::string", label(Ref(M.tvb_entry())), "entry")
    check(p, "their siblings", (by_hand(M.tvb_label_struct(1)), unsafe_string(M.tvb_label_ptr(1.0))), ("int", "double"))
    # The library's own `title_struct` keeps its name.
    check(p, "a name the library has", (M.tvb_title(), M.tvb_title_struct()), ("title", 42))
end

probe("member_functions") do p
    n = M.tvb_shared_leaf()
    check(p, "virtual, through the base", M.tvb_Node_kind(n), "leaf")
    check(p, "inline", M.tvb_Node_name(n), "the shared leaf, with a name longer than the short buffer")
    M.tvb_keep("tagged")
    check(p, "by reference", M.tvb_Node_tag(n), "tagged")
    # Over the object's own string, of an object made for the call alone.
    ok = true
    for i in 1:300
        ok &= M.tvb_Node_name(M.ManagedNode("a node of its own, number $i")) == "a node of its own, number $i"
        i % 100 == 0 && GC.gc()
    end
    check(p, "an object nobody else holds", ok, true)
end

payload(q) = R.member(q, :payload)
probe("members_of_an_object") do p
    e = M.tvb_envelope("held by Julia")
    check(p, "a field of what Julia holds", e.fixed, LONG)
    check(p, "by name", R.member(e, :fixed), LONG)
    check(p, "through a record", (R.member(e, :msg, :payload), R.member(e, :msg, :tag)), ("the payload", "a\0b\0c"))
    check(p, "a view of nothing", (e.seal, R.member(e, :seal)), ("", ""))
    q = M.tvb_shared_envelope()
    check(p, "through a pointer", (R.member(q, :msg, :payload), typeof(R.member(q, :msg, :payload))), ("the payload", String))
    # Read as it is now.
    m = Ptr{M.Msg}(q) + fieldoffset(M.Envelope, Base.fieldindex(M.Envelope, :msg))
    M.tvb_set_payload(m, "another payload, set by the library")
    check(p, "after a change", payload(m), "another payload, set by the library")
    # The struct is what it was: two fields, in a copy and as a path's end.
    v = unsafe_load(m)
    check(p, "a copied struct", by_hand(v.payload), "another payload, set by the library")
    check(p, "a path into it", R.member(m, :tag, :count_), 5)
    # What only looks like one is its struct.
    check(p, "bytes that are no char", R.member(m, :raw) isa M.Bytes, true)
end

probe("a_member_is_not_written") do p
    q = M.tvb_shared_envelope()
    err = raised(() -> R.setmember!(q, :msg, :payload, "from Julia"))
    check(p, "refused", err isa ArgumentError, true)
    text = err === nothing ? "" : sprint(showerror, err)
    for want in ("`payload` of a C++ `", "cannot be written", "view of characters", "Julia may free")
        occursin(want, text) || push!(p, "the message lacks \"$want\": $text")
    end
    check(p, "const", raised(() -> R.setmember!(q, :fixed, "x")) isa ArgumentError, true)
    check(p, "its neighbour is", (R.setmember!(q, :msg, :level, 9); R.member(q, :msg, :level)), 9)
end

probe("in_a_callback") do p
    got = String[]
    # `const Msg&` arrives as the object's address (spdlog's `sink_it_(const log_msg&)`).
    n = M.tvb_each(3) do msg
        q = Ptr{M.Msg}(msg)
        push!(got, payload(q))
        R.member(q, :level)
    end
    check(p, "called", n, 3)
    check(p, "the payloads", got, ["message 0", "message 1", "message 2"])
end

probe("what_only_looks_like_one") do p
    check(p, "a pointer and a number", M.tvb_entry() isa M.Entry, true)
    check(p, "characters it owns", M.tvb_owner() isa String, false)
    check(p, "bytes that are no char", M.tvb_bytes() isa M.Bytes, true)
    check(p, "wide characters", M.tvb_wide() isa String, false)
    check(p, "elements of a vector", (length(M.tvb_words()), by_hand(M.tvb_words()[2])), (2, "two"))
end

println("PROBE_DONE")
