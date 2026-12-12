# Subprocess probe for test_over_aligned_records_live.jl: loads a wrapper of
# test/over_aligned_test and drives a 64-aligned record the ways a Julia
# caller does: `Ref(x)`, the library's allocator, a by-value return, the
# library's own record holding one, a struct of the caller's own holding one,
# an array. Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# The case that would fault without the fix (`state_clear` on a misplaced
# State: `movaps` on x86-64) is last, so a crash shows as the missing
# PROBE_DONE and every other verdict is still printed.
# Run: julia --project=<RepliBuild> probe.jl <wrapper> <c|cpp>

wrapper, lang = ARGS[1], ARGS[2]

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(unique(p)[1:min(end, 6)], "; ")
    catch e
        "FAIL threw " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE $name: ", verdict)
    flush(stdout)
end

# A module that fails to load ends the probe here, with no PROBE_DONE.
const G = include(wrapper)
import RepliBuild

const misplaced0 = G.state_misplaced()
# The library counts every address of a State it was given that is not a
# multiple of 64: the wrapper must never let one through.
check_none_misplaced!(p) = G.state_misplaced() == misplaced0 ||
    push!(p, "the library was given $(G.state_misplaced() - misplaced0) misplaced State(s)")

refused(f) = try f(); false catch e; e isa ArgumentError || rethrow(); true end

# A caller's own struct holding the record: Julia puts `s` 8 bytes past a
# multiple of 16 (fieldoffset 64 of a 16-aligned object: Julia aligns the
# field for the type's 8, the struct starts at 16).
struct UserHolder
    tag::UInt64
    s::G.State
end

probe("declared") do p
    RepliBuild.AlignedRecords.alignment(G.State) == 64 || push!(p, "State not declared at 64")
    RepliBuild.AlignedRecords.alignment(G.Holder) == 64 || push!(p, "Holder not declared at 64")
    sizeof(G.State) == 128 || push!(p, "sizeof(State) = $(sizeof(G.State))")
end

function ref_round(seed)
    r = Ref(G.State())
    off = G.state_reset(r, UInt64(seed))
    return off == 0 && G.state_total(r) == seed && r[].total == seed && r[].calls == 1
end

probe("ref_is_storage_at_64") do p
    Ref(G.State()) isa RepliBuild.AlignedRecords.AlignedRef || push!(p, "Ref(State()) is a $(typeof(Ref(G.State())))")
    all(s -> ref_round(UInt64(s)), 1:500) || push!(p, "a Ref round trip failed")
    r = Ref{G.State}()
    G.state_reset(r, UInt64(3)) == 0 || push!(p, "Ref{State}() misplaced")
    check_none_misplaced!(p)
end

probe("library_pointer") do p
    s = G.state_new()
    try
        G.state_reset(s, UInt64(11)) == 0 || push!(p, "state_new's pointer misplaced")
        G.state_total(s) == 11 || push!(p, "total")
    finally
        G.state_free(s)
    end
    check_none_misplaced!(p)
end

probe("by_value_return") do p
    v = G.state_make(UInt64(5))
    v.total == 5 && v.acc[8] == 12 || push!(p, "state_make(5) = $(v.total), $(v.acc)")
    G.state_total(Ref(v)) == 5 || push!(p, "state_total(Ref(v))")
    check_none_misplaced!(p)
end

probe("library_holder") do p
    r = Ref(G.Holder())
    G.holder_reset(r, UInt64(9)) == 0 || push!(p, "Holder.s misplaced")
    r[].s.total == 9 || push!(p, "Holder.s not written")
    GC.@preserve r begin
        ps = Ptr{G.State}(Base.unsafe_convert(Ptr{G.Holder}, r) +
                            fieldoffset(G.Holder, findfirst(==(:s), fieldnames(G.Holder))))
        G.state_reset(ps, UInt64(10)) == 0 || push!(p, "Holder.s, by its field, misplaced")
    end
    r[].s.total == 10 || push!(p, "Holder.s not written by its field")
    check_none_misplaced!(p)
end

probe("user_holder_refused") do p
    h = Ref(UserHolder(7, G.State()))
    GC.@preserve h begin
        ps = Ptr{G.State}(pointer_from_objref(h) + fieldoffset(UserHolder, 2))
        UInt(ps) % 64 != 0 || push!(p, "the user's field happened to be at 64; the case proves nothing")
        refused(() -> G.state_reset(ps, UInt64(1))) || push!(p, "state_reset took the misplaced State")
        refused(() -> G.state_total(ps)) || push!(p, "state_total took the misplaced State")
    end
    h[].s == G.State() || push!(p, "the user's State was written")
    check_none_misplaced!(p)
end

probe("arrays_aligned_or_refused") do p
    for _ in 1:200, v in (G.State[G.State()], G.State[G.State() for _ in 1:4], Base.RefValue{G.State}(G.State()))
        try
            G.state_reset(v, UInt64(2)) == 0 || push!(p, "misplaced")
        catch e
            e isa ArgumentError || rethrow()
        end
    end
    check_none_misplaced!(p)
end

probe("thunk_call") do p
    # C++: `state_touch` is not noexcept and goes through a thunk, whose
    # pointer arguments `JITManager.pointer_arg` checks. C: a plain call.
    r = Ref(G.State())
    G.state_touch(r, UInt64(4)) == 0 || push!(p, "Ref misplaced through state_touch")
    h = Ref(UserHolder(7, G.State()))
    GC.@preserve h begin
        ps = Ptr{G.State}(pointer_from_objref(h) + fieldoffset(UserHolder, 2))
        refused(() -> G.state_touch(ps, UInt64(1))) || push!(p, "state_touch took the misplaced State")
    end
    check_none_misplaced!(p)
end

# Last: without the fix this is a segmentation fault on x86-64.
probe("aligned_stores_never_misplaced") do p
    h = Ref(UserHolder(7, G.State()))
    GC.@preserve h begin
        ps = Ptr{G.State}(pointer_from_objref(h) + fieldoffset(UserHolder, 2))
        refused(() -> G.state_clear(ps)) || push!(p, "state_clear took the misplaced State")
    end
    r = Ref(G.state_make(UInt64(8)))
    G.state_clear(r)
    r[].total == 0 || push!(p, "state_clear on Ref(x) did not clear")
end

println("PROBE_DONE")
