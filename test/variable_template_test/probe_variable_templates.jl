# Subprocess probe for test_variable_templates_live.jl. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_variable_templates.jl <wrapper_path>

wrapper, = ARGS
const M = include(wrapper)

has(s) = Base.invokelatest(isdefined, M, Symbol(s))
get_(s) = getfield(M, Symbol(s))

function probe(f, name)
    verdict = try
        p = String[]
        Base.invokelatest(f, p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $name: ", verdict)
end

M.vt_setup()

# Each accessor against `vt::read(i)`, the value C++ reads.
const READS = ["vt_slot_vt_A", "vt_slot_vt_B", "vt_slot_vt_C", "vt_slot_std_pair_int_int", "vt_slot_vt_A_star",
               "vt_numbered_1", "vt_numbered_2", "vt_numbered_minus_3", "vt_kinded_vt_Kind_0", "vt_kinded_vt_Kind_1",
               "vt_typed_double", "vt_typed_long", "vt_Plain_held_vt_A", "vt_Plain_held_vt_B",
               "vt_Reg_vt_A_seen_vt_B", "vt_Reg_vt_A_seen_vt_C", "vt_Reg_vt_A_hits", "vt_Reg_vt_B_hits",
               "vt_Plain_one", "vt_plain", "vt_mark_vt_B", "vt_mark_vt_A"]

probe("values") do p
    for (i, n) in enumerate(READS)
        has(n) || (push!(p, "no $n"); continue)
        (j, c) = (get_(n)(), M.vt_read(i - 1))
        j == c || push!(p, "$n() = $j, C++ reads $c")
    end
    length(unique(M.vt_read(i - 1) for i in eachindex(READS))) == length(READS) || push!(p, "two variables hold one value")
    M.vt_typed_double() isa Float64 && M.vt_typed_long() isa Clong || push!(p, "typed<T>'s type is not T")
end

# A write reaches the instance named and no other.
probe("writes") do p
    unsafe_store!(M.vt_slot_vt_A_ptr(), Cint(-1))
    unsafe_store!(M.vt_Plain_held_vt_B_ptr(), Cint(-2))
    now = (M.vt_read(0), M.vt_read(1), M.vt_read(12), M.vt_read(13))
    now == (-1, 22, 65, -2) || push!(p, "C++ reads $now")
end

probe("pointer_only") do p
    has("vt_text_vt_A_ptr") && has("vt_text_vt_B_ptr") || return push!(p, "no pointer accessor")
    has("vt_text_vt_A") && push!(p, "a value accessor for a std::string")
    s = [unsafe_string(unsafe_load(Ptr{Ptr{UInt8}}(f()))) for f in (M.vt_text_vt_A_ptr, M.vt_text_vt_B_ptr)]
    # A string object begins with the address of its characters (libstdc++).
    s == ["text of A", "text of B"] || push!(p, "the pointers read $s")
end

probe("shared_name_gone") do p
    for n in ("slot", "numbered", "kinded", "typed", "text", "Plain_held", "Reg_vt_A_seen", "mark", "clash", "per_thread"),
        s in ("vt_$n", "vt_$(n)_ptr")
        has(s) && push!(p, "$s is bound")
    end
end

# Two of one name have none; neither does the protected member's instance.
probe("clashes") do p
    for n in names(M; all = true)
        occursin(r"clash|guarded", string(n)) && push!(p, "$n is bound")
    end
end

# The plain thread-local variable is read; an instance says why it is not.
probe("thread_local") do p
    (t = M.vt_plain_tls()) == 12 || push!(p, "vt_plain_tls() = $t")
    e = try
        M.vt_per_thread_vt_A(); ""
    catch err
        sprint(showerror, err)
    end
    occursin("vt::per_thread<vt::A>", e) && occursin("instance of a variable template", e) || push!(p, "it says: $e")
end

println("PROBE_DONE")
