# Subprocess probe for test_wide_readers_live.jl: every member of the records
# gen.jl writes, read and set, against its declared type and C's own value.
# Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper> <N>

const G = include(ARGS[1])
const N = parse(Int, ARGS[2])

function probe(f, name)
    println("reading $name"); flush(stdout)            # what a crash was in
    verdict = try
        p = String[]
        f((what, got, want) -> isequal(got, want) || push!(p, "$what: want $(repr(want)), got $(repr(got))"))
        isempty(p) ? "PASS" : "FAIL $(length(p)) wrong, " * join(first(p, 3), "; ")
    catch e
        "FAIL threw " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE $name: ", verdict); flush(stdout)
end

const NAMES = [Symbol("m", k) for k in 1:N]
const TYPES = Any[getfield(G, Symbol("T", k)) for k in 1:N]

# A name computed at run time, in a compiled function; the name written in one;
# and the name at top level.
computed(v, k) = getproperty(v, NAMES[k])
written(k) = Core.eval(Main, :(v -> v.$(NAMES[k])))
for (name, n) in (("Few", 15), ("Many", N))
    r = Ref(getfield(G, Symbol(name))())
    getfield(G, Symbol("make_", name))(r, 1, 2, 3, 4)
    v = r[]
    tag = reinterpret(Cint, 1.0f0)
    probe("$(name)_computed_names") do eq
        for k in 1:n
            eq("m$k", computed(v, k), TYPES[k](tag))
        end
        eq("read", length(propertynames(v)), n + 5)
    end
    probe("$(name)_written_names") do eq
        for k in unique([1:10; n-4:n])
            f = written(k)
            eq("m$k", Base.invokelatest(f, v), TYPES[k](tag))
            eq("m$k is known where it is written", Base.infer_return_type(f, (typeof(v),)), TYPES[k])
        end
    end
    global top = v
    probe("$(name)_at_top_level") do eq
        for k in 1:n
            eq("m$k", Core.eval(Main, :(top.$(NAMES[k]))), TYPES[k](tag))
        end
    end
    probe("$(name)_its_own_members") do eq
        eq("x to w", (v.x, v.y, v.z, v.w), (1f0, 2f0, 3f0, 4f0))
        eq("the union", typeof(getproperty(v, fieldname(typeof(v), 1))) === fieldtype(typeof(v), 1) ||
                        fieldname(typeof(v), 1) === :_data, true)
        w = G.setproperty(G.setproperty(v, :y, 5), NAMES[n], TYPES[n](reinterpret(Cint, 9f0)))
        eq("set", getfield(G, Symbol("sum_", name))(Ref(w)), 9f0 + 50 + 300 + 4000)
        eq("no such member", try v.nothing_here; false catch; true end, true)
    end
end
for name in ("Wide", "Packed")
    T = getfield(G, Symbol(name))
    r = Ref(T())
    getfield(G, Symbol("fill_", name))(r)
    v = r[]
    at = getfield(G, Symbol("tag_", name))
    probe("$(name)_computed_names") do eq
        for k in 1:N
            eq("m$k", computed(v, k), TYPES[k](1000 + k))
        end
    end
    isdefined(G, :setproperty) && hasmethod(G.setproperty, Tuple{T,Symbol,Any}) && probe("$(name)_set") do eq
        for k in (1, 64, 128, N)
            w = Ref(G.setproperty(v, NAMES[k], TYPES[k](-5)))
            eq("m$k", (at(w, k), sum(at(w, j) for j in 1:N)), (-5, sum(1001:1000+N) - 1000 - k - 5))
        end
    end
end
println("PROBE_DONE")
