# Subprocess probe for test_struct_values_live.jl: what the structs of
# test/struct_values_test take from Julia and give back, each checked by C.
# Prints one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper> c|cpp

const G = include(ARGS[1])
const LANG = ARGS[2]
const RB = G.RepliBuild

function probe(f, name)
    verdict = try
        p = String[]
        f((what, got, want) -> isequal(got, want) || push!(p, "$what: want $(repr(want)), got $(repr(got))"))
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(replace(sprint(showerror, e), '\n' => ' '), 300)
    end
    println("PROBE $name: ", verdict)
end
threw(f) = try f(); nothing catch e; typeof(e) end

# One changed copy, by the verb this wrapper has.
set(x; kw...) = LANG == "c" ? G.with(x; kw...) : G.setproperties(x; kw...)

probe("an_enumerator_into_an_integer_field") do eq
    c = G.custom(G.OP_ADD, G.OP_ADD, (G.OP_ADD, G.OP_NEG))
    eq("constructor", G.custom_sum(Ref(c)), 7_007_006)
    eq("a changed copy", G.custom_sum(Ref(set(G.custom(); id = G.OP_ADD))), 7_000_000)
    LANG == "cpp" && eq("setproperty", G.setproperty(G.custom(), :id, G.OP_ADD).id, Cuint(7))
    eq("integers as before", G.custom_sum(Ref(G.custom(7, 7, (7, -1)))), 7_007_006)
    eq("too large for the field", threw(() -> set(G.custom(); small = G.OP_SUB)), InexactError)
    eq("negative into unsigned", threw(() -> set(G.custom(); id = G.OP_NEG)), InexactError)
end

probe("members_alone_make_a_padded_struct") do eq
    name = "mov"
    GC.@preserve name begin
        r = G.rename_rec(3, pointer(name))
        eq("id, name", G.rename_ok(Ref(r)), 3)
        eq("an enumerator as well", G.rename_ok(Ref(G.rename_rec(G.OP_ADD, pointer(name)))), 7)
        eq("changed copy", G.rename_ok(Ref(set(G.rename_rec(); id = 4, name = pointer(name)))), 4)
    end
    g = G.gaps(1, 2.5, 3)
    eq("three members", G.gaps_sum(Ref(g)), 3102.5)
    eq("the padding is zero", G.zero_gaps(Ref(g)), 1)
end

probe("every_field_padding_included_as_before") do eq
    p7, p6 = ntuple(_ -> 0x01, 7), ntuple(_ -> 0x02, 6)
    g = G.gaps(1, p7, 2.5, 3, p6)
    eq("the value", G.gaps_sum(Ref(g)), 3102.5)
    eq("the padding given is kept", (g._pad_0, g._pad_tail), (p7, p6))
    eq("fields", fieldnames(G.gaps), (:tag, :_pad_0, :v, :s, :_pad_tail))
    eq("zeros", G.gaps(), G.gaps(0, 0, 0))
end

probe("members_named_like_padding") do eq
    n = G.names_rec(1, 2, 3, 0.5)
    eq("the value", G.names_sum(Ref(n)), 321.5)
    eq("by name", (n._pad_0, n._pad_tail), (0x01, 0.5))
end

probe("the_text_in_a_char_array") do eq
    r = Ref(G.insn())
    G.insn_fill(r)
    i = r[]
    eq("the field is its bytes", i.mnemonic[1:4], (0x6d, 0x6f, 0x76, 0x00))
    eq("the field's type", fieldtype(G.insn, :mnemonic), NTuple{8,UInt8})
    eq("text", RB.text(i.mnemonic), "mov")
    eq("no NUL", RB.text(i.full), "abcd")
    eq("rows", RB.text(i.rows, 6), ["one", "three"])
    eq("signed char", RB.text(i.sc), "hé")
    eq("empty", RB.text(G.insn().mnemonic), "")
end

if LANG == "c"
    probe("a_function_of_the_structs_name_keeps_its_calls") do eq
        eq("the function", G.pair3(6, 7), 42)
        p = G.pair3(1, (0x00, 0x00, 0x00), 5)
        eq("the constructor with every field", G.pair3_n(Ref(p)), 5)
        eq("the changed copy", G.pair3_n(Ref(G.with(G.pair3(); n = 9))), 9)
    end
end

println("PROBE_DONE")
