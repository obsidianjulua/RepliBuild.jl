# Subprocess probe for test_own_view_live.jl: the members of a library's own view of
# characters, read through the wrapper of own_view_test. A view over freed memory reads
# through a bad pointer, so this runs in a child. Prints one "PROBE <case>: PASS|FAIL …"
# line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_own_view.jl <wrapper_path> [jit|aot]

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
const LONG = "a text that is longer than any short string buffer keeps inside itself"
# What a freed temporary would be written over by.
stir() = (GC.gc(); foreach(_ -> Libc.free(ccall(:memset, Ptr{Cvoid}, (Ptr{Cvoid}, Cint, Csize_t), Libc.malloc(72), 0x23, 72)), 1:200);
          [String(rand(UInt8('A'):UInt8('Z'), 71)) for _ in 1:2000]; nothing)

if MODE == "aot"
    probe("aot_thunks_resolved") do p
        unresolved = [sym for (slot, sym) in M._THUNK_SLOTS if slot[] == C_NULL]
        isempty(unresolved) || push!(p, "unresolved: $(first(unresolved, 3))")
    end
end

probe("data_is_size_characters") do p
    for (i, want) in ((0, "alpha"), (1, "beta"), (2, "gamma"), (3, "a\0b\0c"), (4, ""))
        v = Ref(M.ov_word_struct(i))
        check(p, "word($i)", M.ov_word(i), want)
        check(p, "size($i)", Int(M.ov_Slice_size(v)), sizeof(want))
        check(p, "data($i)", (M.ov_Slice_data(v), M.ov_Slice_data(v) isa String), (want, true))
        check(p, "c_str($i)", M.ov_Slice_c_str(v), want)
        # From where they point to the view's end.
        check(p, "begin($i)", M.ov_Slice_begin(v), want)
        check(p, "end($i)", M.ov_Slice_end(v), "")
        # The addresses are what they were.
        (d, b, e) = pointer.((M.ov_Slice_data_ptr(v), M.ov_Slice_begin_ptr(v), M.ov_Slice_end_ptr(v)))
        check(p, "addresses($i)", (d == b, Int(e - d)), (true, sizeof(want)))
        GC.@preserve v check(p, "by a pointer($i)", M.ov_Slice_data(Base.unsafe_convert(Ptr{M.Slice}, v)), want)
    end
    v = Ref(M.ov_word_struct(0))
    M.ov_Slice_remove_prefix(v, 2)
    check(p, "after remove_prefix", M.ov_Slice_data(v), "pha")
    # A plain function reading them: compiled, not at top level.
    f() = (w = Ref(M.ov_word_struct(1)); M.ov_Slice_data(w))
    check(p, "in a function", unique([f() for _ in 1:10_000]), ["beta"])
end

probe("a_member_that_gives_other_text") do p
    v = Ref(M.ov_word_struct(1))
    check(p, "a C string of its own", M.ov_Slice_kind(v), "a slice")
    check(p, "one character", M.ov_Slice_operatorindex(v, 0), Cchar('b'))
    # A view of nothing: its data() is null, as before.
    n = Ref(M.Look())
    M.ov_Look_Look(n)
    check(p, "null", M.ov_Look_data(n), nothing)
end

probe("a_julia_string_is_not_kept") do p
    v = Ref(M.Slice())
    M.ov_Slice_Slice(v)
    for (name, f) in ("the constructor" => M.ov_Slice_Slice, "assign" => M.ov_Slice_assign, "operator=" => M.ov_Slice_operatorassign)
        for s in (LONG, "short", SubString(LONG, 3), "")
            e = raised(() -> f(v, s))
            e isa ArgumentError || push!(p, "$name given $(repr(s)): $(repr(e))")
            e isa ArgumentError && (occursin("std_string(text)", e.msg) && occursin("`ov::Slice`", replace(e.msg, "`Slice`" => "`ov::Slice`")) ||
                                    push!(p, "$name says: $(e.msg)"))
        end
        check(p, "$name left the view alone", M.ov_Slice_data(v), "")
    end
end

probe("a_lasting_string_is_kept") do p
    for text in (LONG, "short", "a\0b" * LONG)
        s = M.std_string(text)
        for f in (M.ov_Slice_Slice, M.ov_Slice_assign, M.ov_Slice_operatorassign)
            v = Ref(M.Slice())
            M.ov_Slice_Slice(v)
            GC.@preserve s begin
                f(v, s)
                stir()
                check(p, "$f", (M.ov_Slice_data(v), M.ov_Slice_str_abi_cxx11(v)), (text, text))
            end
        end
    end
end

probe("the_callers_own_characters") do p
    # From characters and a count: a String's are the caller's own, as before.
    v = Ref(M.Slice())
    s = String(collect(UInt8, LONG))
    GC.@preserve s begin
        M.ov_Slice_Slice(v, s, 6)
        stir()
        check(p, "a String", M.ov_Slice_data(v), first(LONG, 6))
        M.ov_Slice_Slice(v, pointer(s), sizeof(s))
        check(p, "a pointer", M.ov_Slice_data(v), LONG)
        b = collect(codeunits(LONG))
        GC.@preserve b (M.ov_Slice_Slice(v, b, 4); check(p, "a byte vector", M.ov_Slice_data(v), first(LONG, 4)))
        # A copy made for the call is not.
        for x in (SubString(s, 3), M.std_string(LONG))
            e = raised(() -> M.ov_Slice_Slice(v, x, 5))
            (e isa ArgumentError && occursin("String(text)", e.msg)) || push!(p, "a $(typeof(x)): $(repr(e))")
        end
        # Over another view.
        l = Ref(M.Look())
        M.ov_Look_Look(l, s, 2, 1)
        stir()
        check(p, "through a std::string_view", M.ov_Look_data(l), LONG[3:end-1])
        raised(() -> M.ov_Look_Look(l, SubString(s, 3), 2, 1)) isa ArgumentError || push!(p, "a SubString at a std::string_view")
    end
end

probe("the_librarys_own_string_class") do p
    check(p, "taken for a call", Int(M.ov_str_length(LONG)), sizeof(LONG))
    l = Ref(M.Look())
    M.ov_Look_Look(l)
    e = raised(() -> M.ov_Look_Look(l, LONG))
    (e isa ArgumentError && occursin("make_Str(text)", e.msg)) || push!(p, "refused: $(repr(e))")
    s = M.make_Str(LONG)
    GC.@preserve s begin
        M.ov_Look_Look(l, s)
        stir()
        check(p, "one that lasts", M.ov_Look_data(l), LONG)
    end
end

probe("strings_still_pass_everywhere_else") do p
    # Where the view itself is taken, over the Julia string for the call.
    check(p, "const&", Int.((M.ov_length(LONG), M.ov_length("a\0b\0c"), M.ov_length(""), M.ov_length(SubString(LONG, 3)))),
          (sizeof(LONG), 5, 0, sizeof(LONG) - 2))
    check(p, "by value", (M.ov_count("banana", Cchar('a')), M.ov_count("a\0b\0a", Cchar('a'))), (3, 2))
    # A member of the view that only reads a std::string.
    v = Ref(M.ov_word_struct(0))
    check(p, "a const member", (M.ov_Slice_starts_with(v, "al"), M.ov_Slice_starts_with(v, "x")), (true, false))
    check(p, "a member that is not const", (M.ov_Slice_consume(v, "al"), M.ov_Slice_data(v)), (true, "pha"))
    # A view a longer-lived object's member returns.
    it = Ref(M.ov_first())
    check(p, "Iterator::key", M.ov_Iterator_key(it), "alpha")
    M.ov_Iterator_next(it)
    k = Ref(M.ov_Iterator_key_struct(it))
    check(p, "Iterator::key, its struct", (M.ov_Slice_data(k), M.ov_Iterator_key(it)), ("beta", "beta"))
end

probe("what_only_looks_like_one") do p
    # Text copies what it is given: a Julia string is a temporary it need not keep.
    t = M.ManagedText(LONG)
    stir()
    check(p, "the constructor", M.ov_Text_data(t), LONG)
    M.ov_Text_assign(t, "other")
    check(p, "assign", M.ov_Text_data(t), "other")
end

println("PROBE_DONE")
