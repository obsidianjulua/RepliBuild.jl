# Subprocess probe for test_template_dtor_thunks_live.jl: the members of a
# [types] templates class template, called through the wrapper of
# template_dtor_test. Prints one "PROBE <case>: PASS|FAIL …" line each, then
# PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_template_dtor.jl <wrapper_path>

using RepliBuild

wrapper, = ARGS
const M = include(wrapper)

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e), 400)
    end
    println("PROBE $name: ", verdict)
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")

# Where the thunks come from: the thunks library wrap compiled, or the JIT.
println("PROBE thunks_from: PASS ", isempty(M.THUNKS_LIBRARY_PATH) ? "jit" : "aot")

probe("returned_by_value") do p
    b = Ref(M.tb_make_box(7))
    check(p, "get(make_box(7))", M.tb_Box_int_get(b), Int32(7))
end

probe("members_named_like_container_methods") do p
    b = Ref(M.tb_make_box(3))
    M.tb_Box_int_fire(b, 2)
    M.tb_Box_int_fire(b, 3)
    check(p, "count()", M.tb_Box_int_count(b), Int32(5))
    check(p, "size()", M.tb_Box_int_size(b), 1)
end

probe("destructor") do p
    b = Ref(M.tb_make_box(9))
    M.tb_Box_int_destroy_Box(b)
    check(p, "get() after ~Box()", M.tb_Box_int_get(b), Int32(0))
end

probe("container_beside_it") do p
    check(p, "sum([1, 2, 3])", M.tb_sum(Int32[1, 2, 3]), Int32(6))
    # The STL factories call the JIT's thunks whatever the wrapper's mode
    # (`JITManager.invoke`), and an AOT wrapper starts no JIT: the factory is
    # asked of the JIT wrapper only.
    if isempty(M.THUNKS_LIBRARY_PATH)
        v = M.create_std_vector_int()
        push!(v, Int32(4))
        push!(v, Int32(5))
        check(p, "length(vector)", length(v), 2)
    end
end

println("PROBE_DONE")
