# Subprocess probe for test_cpp_varargs_byvalue_live.jl: loads the C++ wrapper
# of test/padding_class_test (pads.cpp and variadic.cpp) and calls its
# variadic functions. Each gives the right value, or is refused with the
# reason: never a wrong value and never a crash. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_cpp_varargs.jl <wrapper>

wrapper = ARGS[1]

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(unique(p)[1:min(end, 6)], "; ")
    catch e
        "FAIL threw " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE $name: ", verdict)
end

# A module that fails to load ends the probe here, with no PROBE_DONE.
const G = include(wrapper)

# A record from its C image: each member's value at its C offset.
function rec(T, parts...)
    buf = zeros(UInt8, sizeof(T))
    GC.@preserve buf begin
        for (off, v) in parts
            unsafe_store!(Ptr{typeof(v)}(pointer(buf) + off), v)
        end
        return unsafe_load(Ptr{T}(pointer(buf)))
    end
end
fd(a, b) = rec(G.fd, 0 => Cfloat(a), 8 => Cdouble(b))

# What a call did: its value, or the refusal it stated.
function outcome(f, args...)
    try
        return (:value, Base.invokelatest(f, args...))
    catch e
        msg = sprint(showerror, e)
        return (occursin("ABI Safety Trap", msg) ? :refused : :threw, msg)
    end
end

function called(p, what, got, want)
    (kind, v) = got
    kind === :value || return push!(p, "$what: $kind $(first(replace(v, '\n' => ' '), 200))")
    isapprox(v, want) || push!(p, "$what = $(repr(v)), not $(repr(want))")
end

function refused(p, what, got, says)
    (kind, v) = got
    kind === :refused || return push!(p, "$what was not refused: $kind $(first(repr(v), 200))")
    for s in ("is variadic", says)
        occursin(s, v) || push!(p, "$what: the refusal does not say \"$s\": $(first(v, 200))")
    end
end

probe("a_record_by_value_is_refused") do p
    refused(p, "take_fd_and(fd, 0)", outcome(G.take_fd_and, fd(1.5, 2.5), 0), "takes `fd` by value (a record)")
    refused(p, "take_fd_and_Cint(fd, 1, 4)", outcome(G.take_fd_and_Cint, fd(1.5, 2.5), 1, 4),
            "takes `fd` by value (a record)")
    # No padding beside the float: refused all the same, since nothing proves it.
    refused(p, "take_id_and_Cint(id, 1, 4)",
            outcome(G.take_id_and_Cint, rec(G.id, 0 => Cint(3), 8 => 2.5), 1, 4), "takes `id` by value (a record)")
end

probe("a_union_and_a_record_return_are_refused") do p
    refused(p, "take_fu_and_Cint(fu, 1, 4)", outcome(G.take_fu_and_Cint, rec(G.fu, 0 => 2.5), 1, 4),
            "takes `fu` by value (a union)")
    refused(p, "give_fd_and_Cint(1, 4)", outcome(G.give_fd_and_Cint, 1, 4), "returns `fd` (a record)")
    refused(p, "give_fd_and(0)", outcome(G.give_fd_and, 0), "returns `fd` (a record)")
end

probe("scalars_and_addresses_are_called") do p
    called(p, "sum_ints(0)", outcome(G.sum_ints, 0), 0.0)
    called(p, "sum_ints_Cint_Cint_Cint(3, 1, 2, 3)", outcome(G.sum_ints_Cint_Cint_Cint, 3, 1, 2, 3), 6.0)
    called(p, "take_fd_ptr_and_Cint(Ref(fd), 1, 4)", outcome(G.take_fd_ptr_and_Cint, Ref(fd(1.5, 2.5)), 1, 4), 21.5)
end

# The same record, not variadic: its thunk passes it as C++ does.
probe("the_record_through_a_thunk_is_right") do p
    called(p, "take_fd(fd(1.5, 2.5))", outcome(G.take_fd, fd(1.5, 2.5)), 17.5)
end

println("PROBE_DONE")
