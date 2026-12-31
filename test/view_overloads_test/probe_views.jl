# Subprocess probe for test_view_overloads_live.jl: overloads that take a view of
# characters, called from Julia through the wrapper of view_overloads_test. Each
# function answers its number (vo.hpp) times 10000 plus what it was given. Prints
# one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_views.jl <wrapper_path>

using RepliBuild

const M = include(ARGS[1])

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
function check(p, what, f, want)
    got = try f() catch e; first(sprint(showerror, e), 120) end
    isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")
end
raised(f) = try f(); nothing catch e; e end

const SV = M.basic_string_view_char_std_char_traits_char
sv(s) = SV((fieldtype(SV, 1) <: Integer ? (Csize_t(ncodeunits(s)), pointer(s)) : (pointer(s), Csize_t(ncodeunits(s))))...)

probe("two_views_told_apart_by_the_second_argument") do p
    # C++ for `std::string a, b`: parse(a, b) is the one that takes two views.
    check(p, "parse(s, s)", () -> M.vo_parse("abc", "xy"), 10302)
    check(p, "parse(SubString, s)", () -> M.vo_parse(SubString("xabcx", 2, 4), "xy"), 10302)
    check(p, "parse(\"a\\0b\", s)", () -> M.vo_parse("a\0b", "xy"), 10302)
    a = "abc"; b = "xy"
    GC.@preserve a b begin
        check(p, "parse(view, view)", () -> M.vo_parse(sv(a), sv(b)), 10302)
        check(p, "parse(view, s)", () -> M.vo_parse(sv(a), "xy"), 10302)
        check(p, "parse(s, view)", () -> M.vo_parse("abc", sv(b)), 10302)
    end
    s = M.std_string("xyz")
    check(p, "parse(s, std_string)", () -> M.vo_parse("abc", s), 10303)
end

probe("a_view_beside_two_numbers") do p
    check(p, "at(s, 5)", () -> M.vo_at("abc", 5), 30305)
    check(p, "at(s, 2.5)", () -> M.vo_at("abc", 2.5), 40302)
    check(p, "ref(s, 5)", () -> M.vo_ref("abc", 5), 50305)
    check(p, "ref(s, 2.5)", () -> M.vo_ref("abc", 2.5), 60302)
end

probe("other_text_no_call_can_reach_too") do p
    check(p, "pick(s, 5)", () -> M.vo_pick("abc", 5), 70305)
    check(p, "pick(s, 2.5)", () -> M.vo_pick("abc", 2.5), 80302)
    check(p, "tell(s, 2.5)", () -> M.vo_tell("abc", 2.5), 90302)
    check(p, "tell(s, 5)", () -> M.vo_tell("abc", 5), 100305)
end

probe("a_c_string_that_took_the_string_keeps_it") do p
    check(p, "add(s)", () -> M.vo_add("abc"), 110300)
    check(p, "add(kind)", () -> M.vo_add(M.named), 130100)
    check(p, "both(s, s)", () -> M.vo_both("abc", "xy"), 150302)
    check(p, "over(s, 5)", () -> M.vo_over("abc", 5), 180305)
    a = "abc"
    GC.@preserve a begin
        check(p, "add(view)", () -> M.vo_add(sv(a)), 120300)
        check(p, "both(view, view)", () -> M.vo_both(sv(a), sv(a)), 140303)
        check(p, "over(view, 5)", () -> M.vo_over(sv(a), 5), 160305)
        check(p, "over(view, 2.5)", () -> M.vo_over(sv(a), 2.5), 170302)
    end
end

probe("a_member_beside_a_static") do p
    s = M.vo_make_store()
    check(p, "find(store, s)", () -> M.vo_Store_find(s, "abc"), 190300)
    check(p, "find(s, 1, 2)", () -> M.vo_Store_find("abc", 1, 2), 200303)
    check(p, "get(store, s)", () -> M.vo_Store_get(s, "abc"), 210300)
    check(p, "get(s)", () -> M.vo_Store_get("abc"), 220300)
    M.vo_free_store(s)
end

println("PROBE_DONE")
