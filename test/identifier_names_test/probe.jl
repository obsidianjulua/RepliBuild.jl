# Subprocess probe for test_identifier_names_live.jl: loads a wrapper of
# test/identifier_names_test and uses every enum, enumerator, record and
# member whose library name Julia or the wrapper has a use for. Prints one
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

function same(p, what, got, want)
    isequal(got, want) || push!(p, "$what = $(repr(got)), not $(repr(want))")
end
bound(n) = isdefined(G, n)
# A union value, as the C `int` at its start: a record of its bytes, or (a
# field of the C++ wrapper's struct) the bytes themselves.
int_of(u) = only(reinterpret(Cint, collect(u isa Tuple ? u : getfield(u, 1))[1:4]))

probe("enumerators_julia_will_not_bind") do p
    same(p, "Kind_ccall", Integer(G.Kind_ccall), 1)
    same(p, "Kind_cglobal", Integer(G.Kind_cglobal), 2)
    same(p, "kind_next(KIND_PLAIN)", G.kind_next(G.KIND_PLAIN), G.Kind_ccall)
    same(p, "kind_next(Kind_ccall)", G.kind_next(G.Kind_ccall), G.Kind_cglobal)
    # `Union` is the docstrings': the enumerator is the enum's, under either
    # generator's name for it.
    u = lang == "c" ? G.Kind_Union : G.c_Union
    same(p, "the enumerator Union", Integer(u), 3)
    same(p, "kind_next(Kind_cglobal)", G.kind_next(G.Kind_cglobal), u)
    G.Kind_ccall isa G.Kind || push!(p, "Kind_ccall is a $(typeof(G.Kind_ccall))")
end

probe("docstrings_keep_tuple_and_union") do p
    # Every documented function of the module was defined, so these two were
    # Base's when its docstrings were recorded.
    getfield(G, :Tuple) === Base.Tuple || push!(p, "the module's Tuple is $(getfield(G, :Tuple))")
    getfield(G, :Union) === Base.Union || push!(p, "the module's Union is $(getfield(G, :Union))")
    t = G.tuple_make(3, 4)
    t isa G.c_Tuple || push!(p, "tuple_make returned a $(typeof(t))")
    same(p, "fields of tuple_make(3, 4)", (t.a, t.b), (Cint(3), Cint(4)))
    same(p, "tuple_sum(tuple_make(3, 4))", G.tuple_sum(t), 34)
    haskey(Base.Docs.meta(G), Base.Docs.Binding(G, :tuple_sum)) || push!(p, "tuple_sum has no docstring")
end

probe("enum_types_julia_refuses") do p
    same(p, "quote_after(QUOTE_A)", G.quote_after(G.QUOTE_A), G.QUOTE_B)
    same(p, "quote_after(QUOTE_C)", G.quote_after(G.QUOTE_C), G.QUOTE_A)
    G.QUOTE_B isa G.c_quote || push!(p, "QUOTE_B is a $(typeof(G.QUOTE_B))")
    same(p, "mode_or(MODE_READ, MODE_EXEC)", Integer(G.mode_or(G.MODE_READ, G.MODE_EXEC)), 5)
    G.c_macro === Cuint || push!(p, "c_macro is $(G.c_macro)")          # a bitmask: an integer alias
    same(p, "under_of(7)", G.under_of(7), G.UNDER_SEVEN)
    G.UNDER_NINE isa G.c__ || push!(p, "UNDER_NINE is a $(typeof(G.UNDER_NINE))")
    same(p, "an undeclared value", Integer(G.under_of(4)), 4)           # the enum is open
end

probe("records_named_like_the_wrappers_own") do p
    # The wrapper's own function is still its own.
    (G._check_build_identity isa Function) || push!(p, "_check_build_identity is a $(typeof(G._check_build_identity))")
    c = G.c_check_build_identity(Cint(41))
    same(p, "identity_v(Ref(c))", G.identity_v(Ref(c)), 42)
    same(p, "cglobal_n(c_cglobal(21))", G.cglobal_n(G.c_cglobal(Cint(21))), 42)
end

probe("members_named_like_the_wrappers_fields") do p
    x = G.padded_make(1, 2, 3)
    same(p, "padded_sum(padded_make(1, 2, 3))", G.padded_sum(x), 123)
    names = fieldnames(G.padded)
    same(p, "fields of padded", names, (:_pad_0, :_pad_0_, :_pad_tail, :baremodule_, :_pad_tail_))
    same(p, "the library's three members", (Int(x._pad_0), Int(x._pad_tail), Int(x.baremodule_)), (1, 2, 3))
    same(p, "sizeof(padded)", sizeof(G.padded), 12)
end

# A member read from a compiled function, as a caller's code reads it. A byte
# blob's getter once read through a `Ref` nothing preserved, and from a
# function it read a dead stack slot (right at top level, wrong here).
member_n(k) = k.n
member_one(x) = x.one

probe("member_types_as_declared") do p
    h = G.holder_make(5, 4, G.QUOTE_C)
    same(p, "holder_sum", G.holder_sum(Ref(h)), 546)
    same(p, "get_bits(h)", Int(G.get_bits(h)), 5)
    same(p, "get_q(h)", G.get_q(h), G.QUOTE_C)
    same(p, "get_zero(h), as an int", int_of(G.get_zero(h)), 4)
    k = G.keeps_make(7, 9)
    same(p, "keeps_sum", G.keeps_sum(Ref(k)), 79)
    same(p, "k.n", Int(k.n), 7)
    same(p, "k.n read in a function", Int(member_n(k)), 7)
    same(p, "k.zero, as an int", int_of(k.zero), 9)
    # The union is declared once, under one name: `c_x`, because an
    # accessor's own argument is called `x` where it writes the type
    # (`getproperty(x::keeps, s)` reads `zero` as `x(bytes)` in C++ and with
    # `Ptr{x}` in C).
    U = typeof(G.get_zero(h))
    same(p, "the union's name", nameof(U), :c_x)
    typeof(k.zero) === U || push!(p, "k.zero is a $(typeof(k.zero))")
end

probe("a_member_called_anon1") do p
    a = G.anon_make(5, 1.5f0, 9)
    same(p, "a._anon1", Tuple(Int.(a._anon1)), (5, 6))
    inner = a._anon1_
    inner isa NTuple{8, UInt8} && (inner = G.anon_anon1(inner))        # a field of bytes: the record they are
    same(p, "the nameless member's float", G.get_a(inner), 1.5f0)
    same(p, "the nameless member's bitfield", Int(G.get_b(inner)), 9)
    same(p, "member_offset(:anon, :_anon1)", G.member_offset(:anon, :_anon1), 0)
    same(p, "member_offset(:anon, :_anon1_)", G.member_offset(:anon, :_anon1_), 16)
end

probe("member_types_named_like_julias") do p
    # A member whose type is the library's `struct NTuple` or `enum Ptr`.
    x = G.boxes_make(1, 2, G.PTR_HIGH)
    B = typeof(x)
    same(p, "sizeof(boxes)", sizeof(B), 48)
    same(p, "struct_size(:boxes)", G.struct_size(:boxes), 48)
    for (m, off) in ((:one, 0), (:p, 8), (:two, 12), (:at, 32), (:tag, 40))
        same(p, "member_offset(:boxes, :$m)", G.member_offset(:boxes, m), off)
        same(p, "fieldoffset of $m", Int(fieldoffset(B, Base.fieldindex(B, m))), off)
    end
    N = typeof(x.one)
    N <: Tuple && push!(p, "boxes.one is a $N, not the library's NTuple")
    typeof(x.two) === NTuple{2, N} || push!(p, "boxes.two is a $(typeof(x.two))")
    same(p, "x.one", (Int(x.one.a), Int(x.one.b)), (1, 2))
    same(p, "x.one read in a function", (Int(member_one(x).a), Int(member_one(x).b)), (1, 2))
    same(p, "x.two", [(Int(t.a), Int(t.b)) for t in x.two], [(2, 3), (3, 4)])
    same(p, "x.p", x.p, G.PTR_HIGH)
    x.p isa Integer && push!(p, "boxes.p is a $(typeof(x.p)), not the library's enum")
    x.at isa Ptr || push!(p, "boxes.at is a $(typeof(x.at))")
    same(p, "x.at", UInt(x.at), UInt(0))
    same(p, "x.tag", Char(x.tag), 'k')
    same(p, "boxes_sum(boxes_make(1, 2, PTR_HIGH))", G.boxes_sum(x), 1303)
    # An array of the library's `struct Cint`, by value both ways.
    r = G.pair_make(5, 6)
    same(p, "sizeof(pair_of)", sizeof(typeof(r)), 32)
    same(p, "r.two", [(Int(t.v), Int(t.w)) for t in r.two], [(5, 7), (6, 9)])
    same(p, "pair_sum(pair_make(5, 6))", G.pair_sum(r), 5769)
end

println("PROBE_DONE")
