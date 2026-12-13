# Subprocess probe for test_virtual_record_dispatch_live.jl: calls virtual
# member functions that take or return a record by value through a pointer to
# the base class, on a Square and a Circle, and checks each answer against the
# one C++ gives (the library's `cpp_*` functions, which make the same call in
# C++) and against the value written here. A C++ exception no thunk caught
# would end the process, which is why this is a child. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_virtual_records.jl <wrapper_path> jit|aot

wrapper, mode = ARGS
using RepliBuild
const M = include(wrapper)
const JM = RepliBuild.JITManager

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(unique(p)[1:min(end, 4)], "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $name: ", verdict)
    flush(stdout)
end

# kind: 0 a Square of side 2, 1 a Circle of radius 3, both as `Shape*`.
with_shape(f, kind) = (s = M.vr_make_shape(kind); try f(s) finally M.vr_drop_shape(s) end)

if mode == "aot"
    probe("aot_thunks_resolved") do p
        unresolved = [sym for (slot, sym) in M._THUNK_SLOTS if slot[] == C_NULL]
        isempty(unresolved) || push!(p, "unresolved: $(first(unresolved, 3))")
    end
else
    probe("jit_engine_initialized") do p
        (@atomic JM.GLOBAL_JIT.initialized) || push!(p, "no engine")
        errs = [sprint(showerror, e.init_error) for e in JM.GLOBAL_JIT.engines if e.init_error !== nothing]
        isempty(errs) || push!(p, first(errs))
    end
end

const SQUARE_NAME = "square, a shape with four equal sides"

probe("class_return_through_the_base") do p
    for (kind, want) in ((0, SQUARE_NAME), (1, "circle"))
        with_shape(kind) do s
            got = M.vr_Shape_name_abi_cxx11(s)
            cpp = M.vr_cpp_name_abi_cxx11(s)
            (got, cpp) == (want, want) || push!(p, "kind $kind: Shape_name = $(repr(got)), C++ = $(repr(cpp))")
        end
    end
end

probe("small_record_return_through_the_base") do p
    for (kind, want) in ((0, (0.0, 2.0)), (1, (-3.0, 3.0)))
        with_shape(kind) do s
            got = M.vr_Shape_bounds(s)
            cpp = M.vr_cpp_bounds(s)
            ((got.lo, got.hi), (cpp.lo, cpp.hi)) == (want, want) ||
                push!(p, "kind $kind: Shape_bounds = $got, C++ = $cpp")
        end
    end
end

probe("hidden_pointer_return_through_the_base") do p
    with_shape(0) do s
        got = M.vr_Shape_corners(s)
        want = (0.0, 2.0, 4.0, -2.0)
        cpp = Tuple(M.vr_cpp_corner(s, i) for i in 0:3)
        (Tuple(got.v), cpp) == (want, want) || push!(p, "Shape_corners = $got, C++ = $cpp")
    end
    # Circle does not override it: the base class's version is C++'s answer.
    with_shape(1) do s
        got = M.vr_Shape_corners(s)
        Tuple(got.v) == (0.0, 0.0, 0.0, 0.0) == Tuple(M.vr_cpp_corner(s, i) for i in 0:3) ||
            push!(p, "circle Shape_corners = $got")
    end
end

probe("record_argument_through_the_base") do p
    for (kind, want) in ((0, 9.0), (1, 9.0 * 3.0 / 3.0 * 1.0))
        with_shape(kind) do s
            # Square: (1 + 2) * 3 = 9; Circle: (2 - 1) * 3 * 3 = 9
            got = M.vr_Shape_scaled(s, M.c_Pair(1.0, 2.0), 3.0)
            cpp = M.vr_cpp_scaled(s, 1.0, 2.0, 3.0)
            (got, cpp) == (9.0, 9.0) || push!(p, "kind $kind: Shape_scaled = $got, C++ = $cpp")
        end
    end
end

probe("pure_virtual_class_return") do p
    for (kind, want) in ((0, "polygon"), (1, "round"))
        with_shape(kind) do s
            got = M.vr_Shape_kind_abi_cxx11(s)
            cpp = M.vr_cpp_kind_abi_cxx11(s)
            (got, cpp) == (want, want) || push!(p, "kind $kind: Shape_kind = $(repr(got)), C++ = $(repr(cpp))")
        end
    end
end

probe("exception_from_the_override") do p
    with_shape(0) do s
        (got = M.vr_Shape_risky_abi_cxx11(s, 3)) == "square 3" || push!(p, "Shape_risky(3) = $(repr(got))")
        err = try
            M.vr_Shape_risky_abi_cxx11(s, -1)
            nothing
        catch e
            e
        end
        err isa JM.CxxException || push!(p, "Shape_risky(-1) threw $(typeof(err))")
        err isa JM.CxxException && !occursin("negative", sprint(showerror, err)) &&
            push!(p, "message: $(sprint(showerror, err))")
    end
    with_shape(1) do s   # Circle keeps the base's version
        (got = M.vr_Shape_risky_abi_cxx11(s, 5)) == "base 5" || push!(p, "circle Shape_risky(5) = $(repr(got))")
    end
end

probe("scalar_virtual_unchanged") do p
    for (kind, want) in ((0, 4), (1, 0))
        with_shape(kind) do s
            (got = M.vr_Shape_sides(s)) == want == M.vr_cpp_sides(s) || push!(p, "kind $kind: Shape_sides = $got")
        end
    end
end

probe("non_virtual_member_unchanged") do p
    for (kind, want) in ((0, "shape #4"), (1, "shape #9"))
        with_shape(kind) do s
            (got = M.vr_Shape_label_abi_cxx11(s)) == want || push!(p, "kind $kind: Shape_label = $(repr(got))")
        end
    end
end

probe("override_wrappers_unchanged") do p
    with_shape(0) do s
        (got = M.vr_Square_name_abi_cxx11(s)) == SQUARE_NAME || push!(p, "Square_name = $(repr(got))")
        b = M.vr_Square_bounds(s)
        (b.lo, b.hi) == (0.0, 2.0) || push!(p, "Square_bounds = $b")
    end
end

# A class template's member gets no function of the forced unit: it is called
# by its symbol, which runs `Holder<Pair>::get` on a `PairHolder`. The wrap
# says so; this pins what the call does, against C++'s own answer.
probe("class_template_member_stays_static") do p
    h = M.vr_make_holder()
    try
        got = M.vr_Holder_vr_Pair_get(h)
        (got.lo, got.hi) == (0.0, 0.0) || push!(p, "Holder_get = $got")
        M.vr_cpp_holder_lo(h) == 5.0 || push!(p, "C++ holder lo = $(M.vr_cpp_holder_lo(h))")
    finally
        M.vr_drop_holder(h)
    end
end

println("PROBE_DONE")
