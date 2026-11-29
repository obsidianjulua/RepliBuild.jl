# Subprocess probe for test_cpp_padding_class_live.jl: loads the C++ wrapper of
# test/padding_class_test (pads.cpp and noexcept.cpp) and calls the `noexcept`
# functions, each through whatever its wrapper chose: every value must be
# right. Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_cpp_noexcept.jl <wrapper>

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
# A member of a record, read from its C image.
function at(x, ::Type{V}, off) where {V}
    r = Ref(x)
    return GC.@preserve r unsafe_load(Ptr{V}(Base.unsafe_convert(Ptr{Cvoid}, r) + off))
end

function value(p, what, f, args...; want)
    got = try
        Base.invokelatest(f, args...)
    catch e
        return push!(p, "$what threw $(first(replace(sprint(showerror, e), '\n' => ' '), 200))")
    end
    ok = want isa Function ? want(got) : isapprox(got, want)
    ok || push!(p, "$what = $(repr(got)), not $(want isa Function ? "as wanted" : repr(want))")
end

fd(a, b) = rec(G.fd, 0 => Cfloat(a), 8 => Cdouble(b))

probe("padding_beside_a_float") do p
    value(p, "take_fd_nx(fd(1.5, 2.5))", G.take_fd_nx, fd(1.5, 2.5); want = 17.5)
    value(p, "take_df_nx", G.take_df_nx, rec(G.df, 0 => 1.5, 8 => 2.5f0); want = 17.5)
    value(p, "take_fp_nx", G.take_fp_nx, rec(G.fp, 0 => 1.5f0, 8 => Ptr{Cvoid}(8)); want = 16.0)
    value(p, "give_fd_nx(1.5, 2.5)", G.give_fd_nx, 1.5f0, 2.5;
          want = r -> (at(r, Cfloat, 0), at(r, Cdouble, 8)) == (1.5f0, 2.5))
end

probe("a_record_holding_one") do p
    value(p, "take_outer_nx", G.take_outer_nx, rec(G.outer, 0 => 1.5f0, 8 => 2.5); want = 17.5)
    value(p, "give_outer_nx(1.5, 2.5)", G.give_outer_nx, 1.5f0, 2.5;
          want = r -> (at(r, Cfloat, 0), at(r, Cdouble, 8)) == (1.5f0, 2.5))
    value(p, "take_fd_in_array_nx", G.take_fd_in_array_nx, rec(G.fd_in_array, 0 => 1.5f0, 8 => 2.5); want = 17.5)
end

probe("padding_no_member_is_in") do p
    t(a, c) = rec(G.tail, 0 => Cint(a), 7 => Cchar(c))
    value(p, "take_tail_nx(tail(1), tail(2, 3))", G.take_tail_nx, t(1, 0), t(2, 3); want = 123)
    value(p, "give_tail_nx(5, 6)", G.give_tail_nx, 5, 6;
          want = r -> (at(r, Cint, 0), at(r, Cchar, 7)) == (5, 6))
end

probe("unions") do p
    value(p, "take_fu_nx(fu(2.5))", G.take_fu_nx, rec(G.fu, 0 => 2.5); want = 5.0)
    value(p, "give_fu_nx(2.5)", G.give_fu_nx, 2.5; want = r -> at(r, Cdouble, 0) == 2.5)
    value(p, "take_mixed_nx", G.take_mixed_nx, rec(G.mixed, 0 => Clonglong(3), 8 => 2.5f0); want = 32.5)
    value(p, "take_iu_nx(iu(41))", G.take_iu_nx, rec(G.iu, 0 => Cint(41)); want = 42)
    value(p, "take_holds_fu_nx", G.take_holds_fu_nx, rec(G.holds_fu, 0 => 2.5); want = 5.0)
end

probe("records_julia_and_c_agree_on") do p
    value(p, "take_id_nx", G.take_id_nx, rec(G.id, 0 => Cint(3), 8 => 2.5); want = 32.5)
    value(p, "take_di_nx", G.take_di_nx, rec(G.di, 0 => 1.5, 8 => Cint(4)); want = 19.0)
    value(p, "take_ff_nx", G.take_ff_nx, rec(G.ff, 0 => 1.5f0, 4 => 2.5f0); want = 17.5)
    value(p, "take_big_nx", G.take_big_nx, rec(G.big, 0 => 1f0, 8 => 2.0, 16 => 3.0); want = 123.0)
    value(p, "give_id_nx(3, 2.5)", G.give_id_nx, 3, 2.5; want = r -> (at(r, Cint, 0), at(r, Cdouble, 8)) == (3, 2.5))
    value(p, "give_di_nx(1.5, 4)", G.give_di_nx, 1.5, 4; want = r -> (at(r, Cdouble, 0), at(r, Cint, 8)) == (1.5, 4))
    value(p, "give_ff_nx(1.5, 2.5)", G.give_ff_nx, 1.5f0, 2.5f0;
          want = r -> (at(r, Cfloat, 0), at(r, Cfloat, 4)) == (1.5f0, 2.5f0))
    value(p, "give_big_nx(1, 2, 3)", G.give_big_nx, 1f0, 2.0, 3.0;
          want = r -> (at(r, Cfloat, 0), at(r, Cdouble, 8), at(r, Cdouble, 16)) == (1f0, 2.0, 3.0))
end

println("PROBE_DONE")
