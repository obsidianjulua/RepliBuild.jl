# Subprocess probe for test_member_gaps_live.jl: calls, through the wrapper, the
# members with a ref-qualifier the build forces, and the constructor template
# instances and hidden friends the recipe names. One "PROBE <case>: …" line
# each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper_path>

wrapper, = ARGS
import RepliBuild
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

check(p, what, got, want) = got == want || push!(p, "$what = $(repr(got)), expected $(repr(want))")

parser() = (r = Ref{M.Parser}(); M.mg_Parser_Parser(r); r)

probe("library_functions") do p
    check(p, "version()", M.mg_version(), 4)
    check(p, "parser_size", M.mg_parser_size(parser()), 4)
    check(p, "same::same(1)", M.mg_same_same(1), 2)
end
probe("lvalue_member") do p
    x = parser()
    check(p, "fill(21)", M.mg_Parser_fill(x, 21), 42)
    check(p, "peek() after fill", M.mg_Parser_peek(x), 21)
    check(p, "plain(1)", M.mg_Parser_plain(x, 1), 22)
end
probe("lvalue_kept_over_rvalue") do p
    x = parser()
    M.mg_Parser_fill(x, 5)
    check(p, "take()", M.mg_Parser_take(x), 5)
    check(p, "take() again: the object is not emptied", M.mg_Parser_take(x), 5)
    check(p, "value()", M.mg_Parser_value(x), 5)
    check(p, "value() again: the object is not emptied", M.mg_Parser_value(x), 5)
end
probe("rvalue_only_member") do p
    x = parser()
    M.mg_Parser_fill(x, 9)
    check(p, "drain()", M.mg_Parser_drain(x), 9)
    check(p, "peek() after drain()", M.mg_Parser_peek(x), 0)
end
probe("default_argument_of_a_ref_qualified_member") do p
    x = parser()
    M.mg_Parser_fill(x, 7)
    check(p, "scaled(2)", M.mg_Parser_scaled(x, 2), 15)
    check(p, "scaled(2, 5)", M.mg_Parser_scaled(x, 2, 5), 19)
end
probe("beside_a_template") do p
    check(p, "mix(3)", M.mg_Parser_mix(parser(), 3), 203)
end
probe("ref_qualified_template_instance") do p
    x = parser()
    M.mg_Parser_fill(x, 7)
    got = Int[]
    M.mg_Parser_for_each_std_function_void_intref(x, a -> push!(got, unsafe_load(Ptr{Cint}(a))))
    check(p, "for_each &", got, [7])
    M.mg_Parser_for_each_std_function_void_int(x, a -> push!(got, a))
    check(p, "for_each const &", got, [7, 1007])
end
probe("constructor_template_plain_data") do p
    b = Ref{M.Box}()
    M.mg_Box_Box_int(b, Ref(Cint(4)))
    check(p, "Box(const int&)", M.mg_Box_get(b), 8.0)
    M.mg_Box_Box_int(b, 1, 2, 5)
    check(p, "Box(int, int, int)", M.mg_Box_get(b), 15.0)
    M.mg_Box_Box_double(b, Ref(2.0))
    check(p, "Box(double*), always_inline", M.mg_Box_get(b), 2.5)
    M.mg_Box_Box(b, 1)
    check(p, "Box(char), no template", M.mg_Box_get(b), -1.0)
end
probe("constructor_template_with_new") do p
    before = M.mg_alive()
    v = M.ManagedVal_long(Ref(Clong(41)))
    check(p, "alive()", M.mg_alive(), before + 1)
    check(p, "Val<long>(const long&).get()", M.mg_Val_long_get(v), 41)
    RepliBuild.release!(v)
    check(p, "alive() after release!", M.mg_alive(), before)
end
probe("hidden_friends") do p
    (a, b) = (M.Day(3), M.Day(4))
    check(p, "Day == same", M.mg_operatorassignassign(a, a), true)
    check(p, "Day == other", M.mg_operatorassignassign(a, b), false)
    check(p, "Day <", M.mg_operatorless(Ref(a), Ref(b)), true)
    check(p, "Day < reversed", M.mg_operatorless(Ref(b), Ref(a)), false)
    check(p, "join(Day, 7), a friend", M.mg_join(Ref(a), 7), 307)
    check(p, "join(2.5, 7), a visible overload", M.mg_join(2.5, 7), 9)
end
probe("hidden_friends_of_a_class_template") do p
    pair(x, y) = (r = Ref{M.Pair_int}(); M.mg_v1_Pair_int_Pair(r, x, y); r)
    (a, b) = (pair(1, 2), pair(3, 4))
    check(p, "Pair ==", M.mg_v1_operatorassignassign(a, b), false)
    M.mg_v1_swap(a, b)
    check(p, "Pair == after swap", M.mg_v1_operatorassignassign(b, pair(1, 2)), true)
end
println("PROBE_DONE")
