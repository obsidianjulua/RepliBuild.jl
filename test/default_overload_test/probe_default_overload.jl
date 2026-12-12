# Subprocess probe for test_default_arg_overloads_live.jl: makes the calls
# of test/default_overload_test and checks each against the number the C++
# function that ran returns (see src/default_overload.cpp): a call that
# leaves out arguments the header has no default for must not exist, and a
# call that leaves out real defaults must run the member that has them. In a
# child so a wrong binding cannot take the suite down. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_default_overload.jl <wrapper_path>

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
end

function with_storage(f, sym::Symbol)
    mem = Libc.malloc(M.struct_size(sym))
    try
        f(mem)
    finally
        Libc.free(mem)
    end
end

# Imath's half: H(Tag, unsigned short) has no default, and H(Bits) is
# H(float) in C++. No two-argument entry may take the tag.
probe("tag_constructor_no_default") do p
    with_storage(:H) do h
        applicable(M.dov_H_H, h, M.Bits) && push!(p, "dov_H_H(h, Bits) exists")
        M.dov_H_H(h, M.Bits, 7)
        (v = M.dov_h_value(h)) == 7 || push!(p, "H(Bits, 7): v = $v")
        M.dov_H_H(h, 3f0)
        (v = M.dov_h_value(h)) == 1002 || push!(p, "H(3f0): v = $v")
    end
end

# tinygltf's Value: Box(const unsigned char*, n) has no default, and its
# shorter call compiled as Box(bool). With it gone, the one-argument entry
# that takes text is Box(const char*), with new and in place.
probe("pointer_constructor_no_default") do p
    s = "abc"
    b = M.ManagedBox(s)
    (k = M.dov_box_kind(b)) == 2 || push!(p, "ManagedBox(\"abc\"): kind $k, C++ Box(const char*) is 2")
    b1 = M.ManagedBox(true)
    (k = M.dov_box_kind(b1)) == 1 || push!(p, "ManagedBox(true): kind $k")
    b3 = GC.@preserve s M.ManagedBox(pointer(s), 3)
    (k = M.dov_box_kind(b3)) == 3 || push!(p, "ManagedBox(p, 3): kind $k")
    with_storage(:Box) do mem
        M.dov_Box_Box(mem, s)
        (k = M.dov_box_kind(mem)) == 2 || push!(p, "Box(mem, \"abc\"): kind $k")
        M.dov_Box_destroy_Box(mem)
    end
end

# Calc(Kind, int) has no default: Calc(KB) would be Calc(float). Calc(int,
# double = 1) does: Calc(3) is Calc(3, 1.0), and not Calc(int, int), which
# shares the prefix and has none.
probe("constructor_defaults") do p
    applicable(M._rb_new_Calc, M.KB) && push!(p, "_rb_new_Calc(KB) exists")
    c = M.ManagedCalc(3)
    (r = (M.dov_Calc_base(c), M.dov_Calc_scale(c))) == (3, 1.0) || push!(p, "Calc(3): $r")
    (r = M.dov_Calc_base(M.ManagedCalc(3, 4))) == 107 || push!(p, "Calc(3, 4): $r")
    (r = M.dov_Calc_scale(M.ManagedCalc(3, 2.0))) == 2.0 || push!(p, "Calc(3, 2.0): $r")
    (r = M.dov_Calc_base(M.ManagedCalc(2f0))) == 502 || push!(p, "Calc(2f0): $r")
    (r = M.dov_Calc_base(M.ManagedCalc(M.KB, 4))) == 1014 || push!(p, "Calc(KB, 4): $r")
    with_storage(:Calc) do mem
        applicable(M.dov_Calc_Calc, mem, M.KB) && push!(p, "dov_Calc_Calc(mem, KB) exists")
        M.dov_Calc_Calc(mem, 5)
        (r = (M.dov_Calc_base(mem), M.dov_Calc_scale(mem))) == (5, 1.0) || push!(p, "Calc(mem, 5): $r")
        M.dov_Calc_destroy_Calc(mem)
    end
end

# Member functions, plain, virtual and static: the shorter call of the
# member without defaults is gone, the member with defaults keeps its own.
probe("member_defaults") do p
    c = M.ManagedCalc(0)
    applicable(M.dov_Calc_tag, c, M.KB) && push!(p, "dov_Calc_tag(c, KB) exists")
    applicable(M.dov_Calc_vtag, c, M.KB) && push!(p, "dov_Calc_vtag(c, KB) exists")
    applicable(M.dov_Calc_stag, M.KB) && push!(p, "dov_Calc_stag(KB) exists")
    (r = M.dov_Calc_tag(c, M.KB, 4)) == 1014 || push!(p, "tag(KB, 4) = $r")
    (r = M.dov_Calc_tag(c, 2f0)) == 502 || push!(p, "tag(2f0) = $r")
    (r = M.dov_Calc_add(c, 3)) == 307 || push!(p, "add(3) = $r")
    (r = M.dov_Calc_add(c, 3.0)) == -3 || push!(p, "add(3.0) = $r")
    (r = M.dov_Calc_vadd(c, 3)) == 305 || push!(p, "vadd(3) = $r")
    (r = M.dov_Calc_vtag(c, M.KB, 4)) == 1014 || push!(p, "vtag(KB, 4) = $r")
    (r = M.dov_Calc_sadd(3)) == 303 || push!(p, "sadd(3) = $r")
    (r = M.dov_Calc_stag(M.KB, 4)) == 1014 || push!(p, "stag(KB, 4) = $r")
end

# A reference, an rvalue reference and a record by value ahead of a default.
probe("reference_and_record_defaults") do p
    c = M.ManagedCalc(0)
    (r = M.dov_Calc_refd(c, Ref(M.Big(4, 0, 0, 0)))) == 402 || push!(p, "refd(b) = $r")
    (r = M.dov_Calc_rref(c, Ref(M.Big(4, 0, 0, 0)))) == 404 || push!(p, "rref(b) = $r")
    (r = M.dov_Calc_byval(c, M.Big(4, 0, 0, 0))) == 406 || push!(p, "byval(b) = $r")
    (r = M.dov_Calc_byval(c, M.Big(4, 0, 0, 0), 9)) == 409 || push!(p, "byval(b, 9) = $r")
end

# sh(int, int) and sh(int, double = 2.5) share the prefix: sh(3) is the
# second one's, 3 * 100 + 25.
probe("shared_prefix") do p
    c = M.ManagedCalc(0)
    (r = M.dov_Calc_sh(c, 3)) == 325 || push!(p, "sh(3) = $r")
    (r = M.dov_Calc_sh(c, 3, 4)) == 304 || push!(p, "sh(3, 4) = $r")
    (r = M.dov_Calc_sh(c, 3, 1.5)) == 315 || push!(p, "sh(3, 1.5) = $r")
end

println("PROBE_DONE")
