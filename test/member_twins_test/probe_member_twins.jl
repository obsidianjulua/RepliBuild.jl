# Subprocess probe for test_member_twins_live.jl: records with two members one
# Julia field name would hold, read and written through the wrapper of
# member_twins_test and compared to what C says. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_member_twins.jl <wrapper_path> <c|cpp>

using RepliBuild

wrapper, language = ARGS
const M = include(wrapper)

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e), 300)
    end
    println("PROBE $name: ", replace(verdict, '\n' => ' '))
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")
at(f, x) = (r = Ref(x); GC.@preserve r f(r))
# A changed copy: a C++ wrapper's struct of fields has `setproperty`, a C one's is
# built again from its fields (`end` is the field `end__`).
function changed(v, ps::Pair...)
    language == "cpp" && return foldl((x, p) -> M.setproperty(x, p...), ps; init = v)
    new = Dict((k === :end ? :end__ : k) => x for (k, x) in ps)
    return typeof(v)((get(new, f, getfield(v, f)) for f in fieldnames(typeof(v)))...)
end
filled(f, T) = (r = Ref(T()); GC.@preserve r f(r); r[])

probe("underscores_alone") do p
    v = M.imm32_make(0x1122334455667788, UInt32(21), UInt32(31))
    check(p, "members", (getproperty(v, :_), getproperty(v, :__), v.imm), (0x1122334455667788, UInt32(21), UInt32(31)))
    check(p, "dot syntax", (v._, v.__), (0x1122334455667788, UInt32(21)))
    w = changed(v, :_ => 5, :__ => 6)
    check(p, "C reads what was set", [Int(at(r -> M.imm32_get(r, i), w)) for i in 0:2], [5, 6, 31])
    check(p, "by value", [Int(M.imm32_get_value(w, i)) for i in 0:2], [5, 6, 31])
    check(p, "from its fields", [Int(at(r -> M.pads_get(r, i), M.pads(1, 2, 3))) for i in 0:2], [1, 2, 3])
end

probe("inside_an_unnamed_union") do p
    v = filled(M.instr_fill, M.instr)
    # A C++ wrapper holds an unnamed union as bytes: its record is read there.
    i = language == "c" ? v.imm32 :
        at(r -> unsafe_load(Ptr{M.instr_anon1_imm32}(pointer_from_objref(r))), v)
    check(p, "imm32", (Int(getproperty(i, :_)), Int(getproperty(i, :__)), Int(i.imm)), (11, 22, 33))
end

probe("one_apart") do p
    v = filled(M.twin_fill, M.twin)
    check(p, "members", (v.a_b, v.a__b), (Int32(7), 2.5))
    w = changed(v, :a_b => 8, :a__b => 3.5)
    check(p, "C reads what was set", [at(r -> M.twin_get(r, i), w) for i in 0:1], [8.0, 3.5])
end

probe("a_word_and_its_field_name") do p
    v = M.word(1, 2, 3, 4)
    check(p, "C", [Int(at(r -> M.word_get(r, i), v)) for i in 0:3], [1, 2, 3, 4])
    check(p, "members", Int.((v.type, v.type_, getproperty(v, :end), v.end_)), (1, 2, 3, 4))
    w = changed(v, :end => 30, :type => 10)
    check(p, "C reads what was set", [Int(at(r -> M.word_get(r, i), w)) for i in 0:3], [10, 2, 30, 4])
end

probe("offsets") do p
    for (i, (s, m)) in enumerate([(:imm32, :_), (:imm32, :__), (:pads, :__), (:pads, :___), (:twin, :a__b),
                                  (:word, :type), (:word, :type_), (:word, :end), (:word, :end_)])
        check(p, "member_offset(:$s, :$m)", Int(M.member_offset(s, m)), Int(M.um_offset(i - 1)))
        check(p, "the field at member_offset(:$s, :$m)",
              m in fieldnames(getfield(M, s)) ? Int(fieldoffset(getfield(M, s), Base.fieldindex(getfield(M, s), m))) : :none,
              (s, m) === (:word, :end) ? :none : Int(M.um_offset(i - 1)))
    end
end

probe("bitfields_and_unions") do p
    b = M.bits()
    # C++'s record of bitfields is changed in place, C's setter returns a new one.
    if language == "cpp"
        M.set__!(b, 5)
        M.set___!(b, 17)
    else
        b = M.set___(M.set__(b, 5), 17)
    end
    check(p, "bits", [Int(at(r -> M.bits_get(r, i), b)) for i in 0:1], [5, 17])
    u = M.over(reinterpret(NTuple{4,UInt8}, Int32(99)))
    check(p, "union", Int(at(M.over_get, u)), 99)
end

probe("no_twin_keeps_its_fields") do p
    check(p, "fieldnames", fieldnames(M.lone), (:_, :type_))
    v = M.lone(4, 5)
    check(p, "C", [Int(at(r -> M.lone_get(r, i), v)) for i in 0:1], [4, 5])
    check(p, "both names", Int.((v.__, v._, v.type, v.type_)), (4, 4, 5, 5))
end

language == "cpp" && probe("inherited") do p
    v = M.high(1, 2, 3, 4)
    check(p, "C", [Int(at(r -> M.high_get(r, i), v)) for i in 0:3], [1, 2, 3, 4])
    check(p, "members", Int.((v.a_b, v._, v.a__b, v.__)), (1, 2, 3, 4))
    check(p, "own offsets", Int.((M.member_offset(:high, :a__b), M.member_offset(:high, :__))), (8, 12))
    r = try Int(M.member_offset(:high, :a_b)) catch; :refused end
    check(p, "the inherited member is not this one", r, :refused)
end

println("PROBE_DONE")
