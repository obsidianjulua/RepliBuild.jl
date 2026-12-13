# Subprocess probe for test_vector_return_names_live.jl: calls each function
# template that returns a vector type (or a pointer or reference to one) under
# its own name, and checks the value through the library. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_vector_return.jl <wrapper_path>

wrapper, = ARGS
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

const V2 = NTuple{2, Cdouble}
const V4 = NTuple{4, Cfloat}

# `vx::at<v2d>(p, i)` is `p + i`: the address of the second vector.
probe("pointer_return_v2d") do p
    buf = V2[(1.0, 2.0), (3.0, 4.0)]
    GC.@preserve buf begin
        q = M.vx_at_double_vector_2(pointer(buf), 1)
        UInt(q) == UInt(pointer(buf)) + 16 || push!(p, "at(p, 1) = $q, p = $(pointer(buf))")
        (got = M.vx_first(Ref(unsafe_load(Ptr{V2}(q))))) == 3.0 || push!(p, "first(at(p, 1)) = $got")
    end
end

# The same template at another vector type is another function.
probe("pointer_return_v4f") do p
    buf = V4[(1f0, 2f0, 3f0, 4f0), (5f0, 6f0, 7f0, 8f0)]
    GC.@preserve buf begin
        q = M.vx_at_float_vector_4(pointer(buf), 1)
        (got = M.vx_lane(q, 2)) == 7f0 || push!(p, "lane(at(p, 1), 2) = $got")
    end
end

# `vx::pick<v2d>(a, b, second)` returns a reference to one of its arguments.
probe("reference_return_v2d") do p
    a = Ref{V2}((1.0, 2.0)); b = Ref{V2}((5.0, 6.0))
    GC.@preserve a b begin
        UInt(M.vx_pick_double_vector_2(a, b, 1)) == UInt(Base.unsafe_convert(Ptr{V2}, b)) || push!(p, "pick(a, b, 1) is not b")
        UInt(M.vx_pick_double_vector_2(a, b, 0)) == UInt(Base.unsafe_convert(Ptr{V2}, a)) || push!(p, "pick(a, b, 0) is not a")
    end
end

# A vector by value crosses no thunk yet: each is a refusal, under its name.
probe("by_value_returns_are_refused_by_name") do p
    for (f, args, name) in ((M.vx_splat_double_vector_2, (2.5,), "vx_splat_double_vector_2"),
                            (M.vx_twice_double_vector_2, (Ref{V2}((1.0, 2.0)),), "vx_twice_double_vector_2"))
        try
            f(args...)
            push!(p, "$name returned")
        catch e
            msg = sprint(showerror, e)
            occursin("ABI Safety Trap", msg) && occursin("'$name'", msg) || push!(p, "$name: $(first(msg, 200))")
        end
    end
end

println("PROBE_DONE")
