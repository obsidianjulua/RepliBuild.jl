# Subprocess probe for test_padding_class_live.jl: loads a wrapper of
# test/padding_class_test and calls every function that takes or returns one
# of its records by value. A call must give the right value, or be refused
# with the reason: never a wrong value. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper> c|cpp

wrapper = ARGS[1]
lang = ARGS[2]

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
const ABI = G.RepliBuild.host_record_abi()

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

# What a call did: its value, or the refusal it stated.
function outcome(f, args...)
    try
        return (:value, Base.invokelatest(f, args...))
    catch e
        msg = sprint(showerror, e)
        return (occursin("ABI Safety Trap", msg) ? :refused : :threw, msg)
    end
end

# `refused`: the C wrapper refuses the call on x86-64 SysV and nowhere else;
# everywhere else, and through the C++ wrapper's thunks, the call is made and
# is right. A record whose padding Julia's alignment makes (`fd`, `df`, `fp`,
# a record holding `fd`) is a struct with no padding field, and the C
# wrapper's call is made and right on SysV too.
const REFUSES = lang == "c" && ABI === :sysv

function check(p, what, got, want; refused::Bool)
    (kind, v) = got
    if kind === :value
        (refused && REFUSES) && push!(p, "$what was called on SysV, where ccall misplaces it: $(repr(v))")
        ok = v isa Number && want isa Number ? isapprox(v, want) : isequal(v, want)
        ok || push!(p, "$what = $(repr(v)), not $(repr(want))")
    elseif kind === :refused
        (refused && REFUSES) || push!(p, "$what was refused: $(first(v, 120))")
        (occursin("padding", v) || occursin("byte blob", v)) ||
            push!(p, "$what: the refusal does not say why: $(first(v, 120))")
    else
        push!(p, "$what threw $(first(replace(v, '\n' => ' '), 200))")
    end
end

fd(a, b) = rec(G.fd, 0 => Cfloat(a), 8 => Cdouble(b))

probe("padding_beside_a_float") do p
    check(p, "take_fd(fd(1.5, 2.5))", outcome(G.take_fd, fd(1.5, 2.5)), 17.5; refused = false)
    check(p, "take_df(df(1.5, 2.5))", outcome(G.take_df, rec(G.df, 0 => 1.5, 8 => 2.5f0)), 17.5; refused = false)
    check(p, "take_fp(fp(1.5, p))", outcome(G.take_fp, rec(G.fp, 0 => 1.5f0, 8 => Ptr{Cvoid}(8))), 16.0; refused = false)
    check(p, "take_outer(outer(fd))", outcome(G.take_outer, rec(G.outer, 0 => 1.5f0, 8 => 2.5)), 17.5; refused = false)
    got = outcome(G.give_fd, 1.5f0, 2.5)
    got[1] === :value && (got = (:value, (at(got[2], Cfloat, 0), at(got[2], Cdouble, 8))))
    check(p, "give_fd(1.5, 2.5)", got, (1.5f0, 2.5); refused = false)
end

# The C wrapper's struct is the members alone, so it is built from them.
lang == "c" && probe("the_struct_is_its_members") do p
    fieldnames(G.fd) == (:a, :b) || push!(p, "fieldnames(fd) = $(fieldnames(G.fd))")
    (sizeof(G.fd), fieldoffset(G.fd, 2)) == (16, 8) || push!(p, "fd is $(sizeof(G.fd)) bytes, b at $(fieldoffset(G.fd, 2))")
    check(p, "take_fd(fd(1.5f0, 2.5))", outcome(G.take_fd, G.fd(1.5f0, 2.5)), 17.5; refused = false)
    check(p, "take_df(df(1.5, 2.5f0))", outcome(G.take_df, G.df(1.5, 2.5f0)), 17.5; refused = false)
    check(p, "take_outer(outer(fd(1.5f0, 2.5)))", outcome(G.take_outer, G.outer(G.fd(1.5f0, 2.5))), 17.5; refused = false)
    got = outcome(G.give_fd, 1.5f0, 2.5)
    check(p, "give_fd(1.5, 2.5)", got, G.fd(1.5f0, 2.5); refused = false)
end

probe("padding_no_member_is_in") do p
    t(a, c) = rec(G.tail, 0 => Cint(a), 7 => Cchar(c))
    check(p, "take_tail(tail(1), tail(2, 3))", outcome(G.take_tail, t(1, 0), t(2, 3)), 123; refused = true)
end

probe("a_union_with_a_float_of_its_own") do p
    check(p, "take_fu(fu(2.5))", outcome(G.take_fu, rec(G.fu, 0 => 2.5)), 5.0; refused = true)
    check(p, "take_mixed(mixed(3, 2.5))", outcome(G.take_mixed, rec(G.mixed, 0 => Clonglong(3), 8 => 2.5f0)), 32.5; refused = true)
    got = outcome(G.give_fu, 2.5)
    got[1] === :value && (got = (:value, at(got[2], Cdouble, 0)))
    check(p, "give_fu(2.5)", got, 2.5; refused = true)
end

# The C wrapper only. A C++ wrapper's variadic call is a `@ccall` with no
# verdict on its fixed arguments at all, whatever the record (CLAUDE.md, Open
# problems): this one read the count from the wrong register and ran off its
# argument list.
lang == "c" && probe("the_variadic_path_takes_the_same_verdict") do p
    check(p, "take_fd_and(fd, 0)", outcome(G.take_fd_and, fd(1.5, 2.5), 0), 17.5; refused = false)
    check(p, "take_fd_and_Cint(fd, 1, 4)", outcome(G.take_fd_and_Cint, fd(1.5, 2.5), 1, 4), 21.5; refused = false)
end

probe("through_a_pointer_it_is_right") do p
    check(p, "take_fd_ptr(Ref(fd))", outcome(G.take_fd_ptr, Ref(fd(1.5, 2.5))), 17.5; refused = false)
end

probe("records_julia_and_c_agree_on") do p
    check(p, "take_id", outcome(G.take_id, rec(G.id, 0 => Cint(3), 8 => 2.5)), 32.5; refused = false)
    check(p, "take_di", outcome(G.take_di, rec(G.di, 0 => 1.5, 8 => Cint(4))), 19.0; refused = false)
    check(p, "take_ff", outcome(G.take_ff, rec(G.ff, 0 => 1.5f0, 4 => 2.5f0)), 17.5; refused = false)
    check(p, "take_big", outcome(G.take_big, rec(G.big, 0 => 1f0, 8 => 2.0, 16 => 3.0)), 123.0; refused = false)
    # A union an integer member decides, and a return with padding alone in
    # its second eight bytes.
    check(p, "take_iu(iu(41))", outcome(G.take_iu, rec(G.iu, 0 => Cint(41))), 42; refused = false)
    for (what, got, want) in (
            ("give_iu(7)", outcome(G.give_iu, 7), r -> at(r, Cint, 0) == 7),
            ("give_tail(5, 6)", outcome(G.give_tail, 5, 6), r -> (at(r, Cint, 0), at(r, Cchar, 7)) == (5, 6)),
            ("give_id(3, 2.5)", outcome(G.give_id, 3, 2.5), r -> (at(r, Cint, 0), at(r, Cdouble, 8)) == (3, 2.5)),
            ("give_di(1.5, 4)", outcome(G.give_di, 1.5, 4), r -> (at(r, Cdouble, 0), at(r, Cint, 8)) == (1.5, 4)),
            ("give_ff(1.5, 2.5)", outcome(G.give_ff, 1.5f0, 2.5f0), r -> (at(r, Cfloat, 0), at(r, Cfloat, 4)) == (1.5f0, 2.5f0)),
            ("give_big(1, 2, 3)", outcome(G.give_big, 1f0, 2.0, 3.0),
             r -> (at(r, Cfloat, 0), at(r, Cdouble, 8), at(r, Cdouble, 16)) == (1f0, 2.0, 3.0)))
        got[1] === :value ? (want(got[2]) || push!(p, "$what = $(repr(got[2]))")) :
                            push!(p, "$what: $(got[1]) $(first(replace(got[2], '\n' => ' '), 160))")
    end
end

println("PROBE_DONE")
