# Subprocess probe for test_conflict_trap_fixture.jl: calls every function of
# conflict_trap_test (`cpp`) or conflict_trap_c_test (`c`). A function that a
# name several types of ONE scope share crosses by value must raise the ABI
# Safety Trap; every other one, those of types that share a name across scopes
# included, must return what C++ computed. Prints one
# "PROBE <function>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_conflicts.jl <wrapper_path> <cpp|c>

wrapper, lang = ARGS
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
end

# Some value of each declared argument type: a trap raises before reading it.
zero_of(T) = (T === Any || !isconcretetype(T)) ? 0 : reinterpret(T, zeros(UInt8, sizeof(T)))[1]

function expect_trap(p, fname::Symbol)
    f = getfield(M, fname)
    args = map(zero_of, collect(only(methods(f)).sig.parameters)[2:end])
    try
        r = f(args...)
        push!(p, "$fname returned $r")
    catch e
        msg = sprint(showerror, e)
        e isa ErrorException || push!(p, "$fname threw $(typeof(e)): $(first(msg, 200))")
        occursin("ABI Safety Trap: cannot call '$fname'", msg) || push!(p, "$fname: $(first(msg, 200))")
        occursin("share their name and their scope", msg) || push!(p, "$fname: the message does not say why")
    end
end

if lang == "cpp"
    probe("ct_duo_sum") do p
        (r = M.ct_duo_sum(M.Duo(1, 2))) == 5 || push!(p, "ct_duo_sum = $r")
    end
    # Two `Mode`s, in alpha and beta: two enums now, each with its enumerators.
    probe("ct_mode_value") do p
        (r = M.ct_mode_value(M.MODE_Y)) == 101 || push!(p, "ct_mode_value = $r")
        typeof(M.MODE_Y) === M.alpha_Mode || push!(p, "MODE_Y is a $(typeof(M.MODE_Y))")
    end
    probe("ct_impl_ptr_sum") do p
        buf = Int32[3, 4]                                  # alpha::impl {3, 4}
        r = GC.@preserve buf M.ct_impl_ptr_sum(Ptr{M.alpha_impl}(pointer(buf)))
        r == 34 || push!(p, "ct_impl_ptr_sum = $r")
        (r = M.ct_impl_ptr_sum(Ref(M.alpha_impl(5, 6)))) == 56 || push!(p, "ct_impl_ptr_sum(Ref) = $r")
    end
    probe("ct_duo_twice") do p
        (r = M.ct_duo_twice(M.Duo(1, 2))) == 6 || push!(p, "ct_duo_twice = $r")
    end
    probe("ct_beta_mode") do p
        (r = M.ct_beta_mode(M.MODE_Q)) == 8 || push!(p, "ct_beta_mode = $r")
        typeof(M.MODE_Q) === M.beta_Mode || push!(p, "MODE_Q is a $(typeof(M.MODE_Q))")
    end
    # Types that share a name across scopes, by value: a trap until the scope
    # told them apart (`Compiler._scope_shared_names!`).
    probe("ct_impl_sum") do p
        (r = M.ct_impl_sum(M.alpha_impl(3, 4))) == 34 || push!(p, "ct_impl_sum = $r")
    end
    probe("ct_holder_sum") do p
        (r = M.ct_holder_sum(M.Holder(M.alpha_impl(1, 2), 3))) == 123 || push!(p, "ct_holder_sum = $r")
    end
    probe("ct_alpha_kind") do p
        (r = M.ct_alpha_kind(M.K_B)) == 41 || push!(p, "ct_alpha_kind = $r")
        sizeof(M.alpha_Kind) == 1 || push!(p, "alpha_Kind is $(sizeof(M.alpha_Kind)) bytes")
    end
    probe("ct_vocab_score") do p
        v = M.setproperty(M.setproperty(M.beta_impl(), :scores, 2.5), :n_vocab, 4)   # 16 B, with its tail
        (r = M.ct_vocab_score(v)) == 10.0 || push!(p, "ct_vocab_score = $r")
    end
    probe("ct_kind") do p
        (r = M.ct_kind(1)) === M.K_Q || push!(p, "ct_kind(1) = $(repr(r))")
        (r = M.ct_kind(0)) === M.K_P || push!(p, "ct_kind(0) = $(repr(r))")
        Int(M.K_Q) == 7 || push!(p, "K_Q = $(Int(M.K_Q))")
    end
    # Two `ct_tone`s in one scope, both 4 bytes: one enum, still called.
    probe("ct_tone_value") do p
        (r = M.ct_tone_value(M.ct_tone(1))) == 103 || push!(p, "ct_tone_value = $r")
        (r = M.ct_tone_twice(M.ct_tone(2))) == 4 || push!(p, "ct_tone_twice = $r")
    end
    for f in (:ct_state_one, :ct_statebox_sum, :ct_level_a, :ct_state_two, :ct_state_score, :ct_level_b)
        probe(p -> expect_trap(p, f), String(f))
    end
else
    probe("pt_sum") do p
        (r = M.pt_sum(M.pt(1, 2))) == 5 || push!(p, "pt_sum = $r")
    end
    for f in (:st_one, :st_two)
        probe(p -> expect_trap(p, f), String(f))
    end
end
println("PROBE_DONE")
