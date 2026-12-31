# Subprocess probe for test_tmplarg_array_live.jl. Every call crosses a record
# by value; a wrong class reads the wrong registers or stack slot, or has C++
# store to a misaligned buffer, so this runs in a child. The expected values
# are `src/truth.cpp`'s, the same calls made by C++. Each call is made from a
# compiled function, many times over: a record in the wrong stack slot gave a
# different number on every run.
# Run: julia --project=<RepliBuild> probe.jl <wrapper_path> <truth_output>

using RepliBuild

const M = include(ARGS[1])
const TRUTH = Dict(String(a) => parse(Float64, b) for (a, b) in split.(eachline(ARGS[2])))
const REPEAT = 2000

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

counted(::Type{T}) where {T} = reinterpret(T, ntuple(Float32, Val(sizeof(T) ÷ 4)))

# The number of `REPEAT` calls that did not give `want`, and the last such answer.
@noinline function wrong(f::F, want::Float64) where {F}
    n, last = 0, want
    for _ in 1:REPEAT
        got = Float64(f())
        got == want || (n += 1; last = got)
    end
    return n, last
end
function case(f, name)
    probe(name) do p
        n, got = wrong(f, TRUTH[name])
        n == 0 || push!(p, "$n of $REPEAT calls wrong: got $got, C++ gives $(TRUTH[name])")
    end
end

for R in (:SmallEnum, :SmallNeg, :SmallShort, :SmallGrid, :SmallSame, :MidEnum, :MidSame,
          :BigEnum, :BigNeg, :BigShort, :BigSame, :HugeEnum, :HugeSame)
    fn(kind) = Symbol("ta_", kind, "_", R)
    @eval let s = counted(M.$R)
        case(() -> M.$(fn("sum"))(s), $"sum_$R")
        case(() -> M.$(fn("odd"))(1, 2, 3, 4, 5, 6, 7, s), $"odd_$R")
        case(() -> M.$(fn("even"))(1, 2, 3, 4, 5, 6, 7, 8, s), $"even_$R")
        case(() -> M.$(fn("sum"))(M.$(fn("make"))(2.5)), $"make_$R")
    end
end

# C++ stores a returned 16-aligned object with an aligned store.
for R in (:BigEnum, :BigNeg, :BigShort, :BigSame, :HugeEnum, :HugeSame)
    make = Symbol("ta_make_", R)
    @eval probe($"aligned_$R") do p
        n, got = wrong(() -> (M.$make(1.0); M.ta_last_misalignment()), 0.0)
        n == 0 || push!(p, "$n of $REPEAT buffers misaligned, by $got")
    end
end

case(() -> M.ta_mixed_sum(M.ta_mixed_make(3, -4, 0.5)), "mixed")
case(() -> M.ta_slot_run(M.ta_slot_make(2.5), 6), "slot")
case(() -> M.ta_steps_run(M.ta_steps_make(), 6), "steps")

println("PROBE_DONE")
