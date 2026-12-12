# Subprocess probe for test_base_same_name_live.jl: objects of
# base_same_name_test made from Julia with `new` and passed where C++ takes
# them, the derived one through its conversion to a pointer to its base.
# Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_base_same_name.jl <wrapper_path>

using RepliBuild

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
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")

# Called from compiled functions, so a conversion is what the compiled call uses.
code(e) = M.bsn_code_of(e)
via_base(d) = M.bsn_base_value(d)
via_self(d) = M.bsn_derived_value(d)

probe("class_named_like_its_base") do p
    e = M.Managedexception(42)
    check(p, "code_of(e)", code(e), Int32(42))
    RepliBuild.release!(e)
    check(p, "released", e.handle, Ptr{M.exception}(C_NULL))
end

probe("conversion_to_a_base_of_its_scope") do p
    d = M.Managedderived(5)
    check(p, "Ptr{base} conversion", hasmethod(Base.unsafe_convert, Tuple{Type{Ptr{M.base}}, M.Managedderived}), true)
    check(p, "base_value(d)", via_base(d), Int32(7))
    check(p, "derived_value(d)", via_self(d), Int32(705))
    RepliBuild.release!(d)
end

probe("no_conversion_to_the_other_exception") do p
    # The only conversion to `Ptr{exception}` is the class's own.
    ms = methods(Base.unsafe_convert, Tuple{Type{Ptr{M.exception}}, Any})
    check(p, "methods", count(m -> m.module === M, ms), 1)
end

println("PROBE_DONE")
