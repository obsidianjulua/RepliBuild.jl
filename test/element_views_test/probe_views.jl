# Subprocess probe for test_element_views_live.jl: a Julia vector where C++ takes a
# view of elements, called from Julia through the wrapper of element_views_test.
# Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_views.jl <wrapper_path> [jit|aot]

using RepliBuild

const M = include(ARGS[1])
mode = length(ARGS) >= 2 ? ARGS[2] : "jit"

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $name: ", replace(verdict, '\n' => ' '))
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")
raised(f) = try f(); nothing catch e; e end
says(e, T, words...) = e isa T && all(w -> occursin(w, sprint(showerror, e)), words)

if mode == "aot"
    probe("aot_thunks_resolved") do p
        unresolved = [sym for (slot, sym) in M._THUNK_SLOTS if slot[] == C_NULL]
        isempty(unresolved) || push!(p, "unresolved: $(first(unresolved, 3))")
    end
end

probe("read") do p
    check(p, "Vector{Cint}", M.ev_sum(Cint[1, 2, 3]), 6)
    check(p, "Vector{Int}, converted", M.ev_sum([1, 2, 3]), 6)
    check(p, "a range", M.ev_sum(1:100), 5050)
    check(p, "empty", M.ev_sum(Cint[]), 0)
    check(p, "a contiguous view", M.ev_sum(@view Cint[1, 2, 3, 4][2:3]), 5)
    check(p, "a strided view", M.ev_sum(@view Cint[1, 2, 3, 4][1:2:4]), 4)
    check(p, "const&", M.ev_sum_ref([4, 5]), 9)
    check(p, "&&", M.ev_sum_moved(Cint[6, 7]), 13)
    check(p, "doubles from integers", M.ev_mean([1, 2, 6]), 3.0)
    check(p, "too large", raised(() -> M.ev_sum([typemax(Int64)])) isa InexactError, true)
    check(p, "no number", raised(() -> M.ev_sum(["a"])) isa MethodError, true)
end

probe("in_place") do p
    v = Cint[1, 2, 3]
    GC.@preserve v check(p, "the vector's own memory", M.ev_where(v), UInt(pointer(v)))
    GC.@preserve v check(p, "a view of it", M.ev_where(@view v[2:3]), UInt(pointer(v, 2)))
    b = UInt8[200, 100]
    check(p, "bytes", M.ev_bytes_sum(b), 300)
    check(p, "a string's bytes", M.ev_bytes_sum(codeunits("ab")), 195)
    check(p, "a span of const char", (M.ev_letters(codeunits("a-b")), M.ev_letters(UInt8[0x61, 0xff])), (2, 1))
end

probe("element_types") do p
    check(p, "structs", M.ev_area([M.Pt(0, 0), M.Pt(2, 0), M.Pt(2, 2)]), 2.0)
    check(p, "enumerators", M.ev_reds([M.Red, M.Blue, M.Red]), 2)
    check(p, "a library's own", M.ev_slice_sum([10, 20]), 30)
end

probe("a_fixed_length") do p
    check(p, "four", M.ev_dot4([1, 2, 3, 4]), 11)
    e = raised(() -> M.ev_dot4([1, 2, 3]))
    check(p, "three", says(e, ArgumentError, "exactly 4"), true)
end

probe("written") do p
    v = [1.0, 2.0]
    M.ev_scale(v, 3.0)
    check(p, "Vector{Float64}", v, [3.0, 6.0])
    w = [1.0, 2.0, 3.0]
    M.ev_scale(@view(w[2:3]), 10.0)
    check(p, "a contiguous view", w, [1.0, 20.0, 30.0])
    for x in (Float32[1, 2], [1, 2], 1.0:2.0, @view(w[1:2:3]), Any[1.0])
        e = raised(() -> M.ev_scale(x, 2.0))
        check(p, "$(typeof(x))", says(e, ArgumentError, "Vector{Float64}"), true)
    end
    c = zeros(Cint, 3)
    M.ev_slice_fill(c, 9)
    check(p, "const Slice<int>&", c, Cint[9, 9, 9])
    s = Vector{UInt8}("ab-c")
    check(p, "chars", (M.ev_upper(s), String(copy(s))), (3, "AB-C"))
    check(p, "a string's bytes", says(raised(() -> M.ev_upper(codeunits("ab"))), ArgumentError, "Vector{"), true)
    check(p, "a string", raised(() -> M.ev_upper("ab")) isa MethodError, true)
    t = Cint[1, 2, 50, 3]
    e = raised(() -> M.ev_checked(t, 10))
    check(p, "thrown", occursin("past the limit", sprint(showerror, e)), true)
    check(p, "what it wrote before it threw", t, Cint[-1, -2, 50, 3])
end

probe("returned") do p
    check(p, "std::span<const int>", M.ev_table(), Cint[2, 3, 5, 7, 11])
    check(p, "a copy", (v = M.ev_table(); v[1] = 0; M.ev_table()[1]), 2)
    check(p, "a library's own", M.ev_corners(), [M.Pt(0, 0), M.Pt(1, 0), M.Pt(1, 2)])
    check(p, "empty", M.ev_nothing(), Cint[])
    check(p, "strings", M.ev_names_abi_cxx11(), ["one", "a name longer than a short string holds"])
    s = M.ev_table_struct()
    check(p, "the struct", s isa Vector, false)
    check(p, "the struct goes where a view is taken", (M.ev_sum(s), M.ev_sum_ref(Ref(s))), (28, 28))
    check(p, "a function of the sibling's name", (M.ev_evens(), M.ev_evens_struct()), (Cint[2, 4], 77))
    st = M.ev_store()
    check(p, "a member's", M.ev_Store_items(st), Cint[1, 2, 3])
    check(p, "the store's", M.ev_Store_total(st), 6)
end

probe("no_view") do p
    check(p, "one that owns its elements", raised(() -> M.ev_owner_sum(Cint[1, 2])) isa MethodError, true)
    check(p, "one that holds them inside", raised(() -> M.ev_inline_sum(Cint[1, 2])) isa MethodError, true)
    check(p, "characters take a string", (M.ev_text_length("héllo"), M.ev_view_length("abc")), (6, 3))
    check(p, "...and no vector", raised(() -> M.ev_text_length(UInt8[1, 2])) isa MethodError, true)
end

probe("overloads") do p
    check(p, "std::vector", M.ev_beside_vector([1, 2]), 2)
    check(p, "a pointer", M.ev_beside_pointer(Cint[1, 2]), 2)
    check(p, "a list", M.ev_beside_list([1, 2]), 2)
    check(p, "by element", (M.ev_by_element(Cint[1]), M.ev_by_element([1.0, 2.0])), (101, 202))
    check(p, "a scalar", (M.ev_beside_scalar(Cint[1, 2]), M.ev_beside_scalar(5)), (102, 5))
    s = M.ev_table_struct()
    check(p, "the struct tells them apart", (M.ev_beside_vector(s), M.ev_beside_pointer(s), M.ev_beside_list(s)), (1, 1, 1))
end

# The vector is held across a call made from a compiled function.
function rounds(n)
    total = 0
    for i in 1:n
        total += M.ev_sum(Cint[i, 1]) + M.ev_sum([i]) + sum(M.ev_table())
        i % 50 == 0 && GC.gc()
    end
    return total
end
probe("compiled_and_collected") do p
    check(p, "rounds", rounds(1000), 2 * 500500 + 1000 + 28000)
end

println("PROBE_DONE")
