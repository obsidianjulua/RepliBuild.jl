# Subprocess probe for test_blob_accessors_live.jl: loads a wrapper of
# test/blob_accessors_test, reads what C wrote through every accessor of the
# records, writes through them and lets C check the bytes. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe.jl <wrapper> <c|cpp>

wrapper, lang = ARGS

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

want(p, what, got, w) = isequal(got, w) || push!(p, "$what is $(repr(got)), not $(repr(w))")
refused(f) = try f(); "" catch e; sprint(showerror, e) end
filled(T, f) = (r = Ref(T()); f(r); r[])
xy(t) = map(q -> (q.x, q.y), t)

isblob(T) = fieldnames(T) === (:_data,)

# A reader in a compiled function, which is where a getter that preserves the
# wrong thing reads a dead stack slot.
function hot(l, n)
    s = 0
    for _ in 1:n
        s += l.p[1].x + l.p[2].y + Int(l.k[1]) + l.pals[2].n + l.type_
    end
    return s
end

probe("which_records_are_bytes") do p
    for T in (:line, :node)
        isblob(getfield(G, T)) || push!(p, "$T is not held as bytes")
    end
    # An array of an enum makes nothing bytes.
    for T in (:pal, :book, :op, :detail)
        isblob(getfield(G, T)) && push!(p, "$T is held as bytes")
    end
    for (T, n) in ((:pal, 16), (:book, 36), (:op, 32), (:detail, 40))
        want(p, "sizeof($T)", sizeof(getfield(G, T)), n)
        want(p, "struct_size($T)", G.struct_size(T), n)
    end
    want(p, "op's offsets", [Int(fieldoffset(G.op, Base.fieldindex(G.op, f))) for f in (:type_, :regs, :at, :name)], [0, 4, 16, 24])
end

probe("array_of_an_enum") do p
    a = filled(G.pal, G.pal_fill)
    want(p, "pal", (a.n, Int.(a.c)), (3, (1, 3, 2)))
    a.c isa NTuple{3, G.color} || push!(p, "pal.c is a $(typeof(a.c))")
    b = filled(G.book, G.book_fill)
    want(p, "book", (b.id, b.pages[2].n, Int.(b.pages[2].c)), (7, 4, (1, 3, 2)))
end

probe("by_value") do p
    want(p, "pal_make()", (G.pal_make().n, Int.(G.pal_make().c)), (3, (1, 3, 2)))
    want(p, "pal_sum", G.pal_sum(G.pal_make()), 3132)
end

probe("arrays_in_bytes") do p
    l = filled(G.line, G.line_fill)
    want(p, "line.p", xy(l.p), ((1, 2), (3, 4)))
    l.p isa NTuple{2, G.pt} || push!(p, "line.p is a $(typeof(l.p))")
    want(p, "line.k", Int.(l.k), (3, 1))
    want(p, "line.one", Int(l.one), 2)
    want(p, "line.raw", l.raw, (5, 6, 7))
    want(p, "line.pals", map(q -> (q.n, Int.(q.c)), l.pals), ((3, (1, 3, 2)), (4, (1, 3, 2))))
    s = filled(G.sheet, G.sheet_fill)
    want(p, "sheet.l", map(q -> (Int(q.tag), q.type, xy(q.p)), s.l), ((9, 5, ((1, 2), (3, 4))), (9, 8, ((1, 2), (3, 4)))))
    want(p, "sheet.last", (s.last.type, s.last.raw), (5, (5, 6, 7)))
    n = filled(G.node, G.node_fill)
    want(p, "node.links", xy(n.links), ((2, 3), (4, 5)))
    want(p, "node.w", map(u -> reinterpret(Int32, collect(u.data))[1], n.w), (6, 7))
end

probe("from_a_compiled_function") do p
    l = filled(G.line, G.line_fill)
    want(p, "1000 reads", hot(l, 1000), 1000 * (1 + 4 + 3 + 4 + 5))
    ts = Base.return_types(x -> x.p, (G.line,))
    ts == [NTuple{2, G.pt}] || push!(p, "line.p infers as $ts")
end

probe("pointers_are_typed") do p
    l = filled(G.line, G.line_fill)
    want(p, "types", map(typeof, (l.best, l.table, l.name, l.any, l.hue, l.words)),
         (Ptr{G.pt}, Ptr{Ptr{G.pt}}, Ptr{UInt8}, Ptr{Cvoid}, Ptr{G.color}, Ptr{Cvoid}))
    want(p, "best[2]", unsafe_load(l.best, 2).y, 11)
    want(p, "table[1]", unsafe_load(unsafe_load(l.table)).x, 12)
    want(p, "name", unsafe_string(l.name), "line")
    want(p, "hue[2]", Int(unsafe_load(l.hue, 2)), 3)
    want(p, "node.best", unsafe_load(filled(G.node, G.node_fill).best).x, 8)
    # What an untyped pointer did still does.
    want(p, "null", (G.line().best == C_NULL, G.line().name == C_NULL), (true, true))
    want(p, "as another type", unsafe_load(Ptr{Cint}(l.best)), 8)
end

probe("both_names") do p
    l, o, d = filled(G.line, G.line_fill), filled(G.op, G.op_fill), filled(G.detail, G.detail_fill)
    want(p, "line", (l.type, l.type_), (5, 5))
    want(p, "op", (o.type, o.type_), (5, 5))
    want(p, "set", (G.setproperty(l, :type_, 8).type, G.setproperty(l, :type, 7).type_), (8, 7))
    want(p, "set a field", (G.setproperty(o, :type_, 8).type, G.setproperty(o, :type, 7).type_), (8, 7))
    for T in (:line, :op)
        want(p, "$T offsets", G.member_offset(T, :type), G.member_offset(T, :type_))
    end
    want(p, "line's offset", G.member_offset(:line, :type_), 41)
    if lang == "c"
        # A C11 anonymous member's names are the holder's.
        want(p, "detail", (d.type, d.type_, d.sh.type), (5, 5, 5))
        want(p, "with", (G.with(o; type = 9).type_, G.with(l; type_ = 9).type), (9, 9))
    end
    occursin("no field", refused(() -> l.nope)) || push!(p, "line.nope: " * refused(() -> l.nope))
    isempty(refused(() -> o.nope)) && push!(p, "op.nope was read")
end

probe("written_through") do p
    l = filled(G.line, G.line_fill)
    m = G.setproperties(l; p = (G.pt(21, 22), G.pt(23, 24)), k = (G.GREEN, G.GREEN), one = G.BLUE,
                        type = 6, best = l.best + 8, any = C_NULL, pals = reverse(l.pals))
    want(p, "line_check", G.line_check(Ref(m)), 1)
    s = filled(G.sheet, G.sheet_fill)
    want(p, "sheet_check", G.sheet_check(Ref(G.setproperties(s; l = reverse(s.l), last = s.l[2]))), 1)
    n = filled(G.node, G.node_fill)
    want(p, "node_check", G.node_check(Ref(G.setproperties(n; links = reverse(n.links), w = reverse(n.w)))), 1)
    isempty(refused(() -> G.setproperty(l, :p, (G.pt(1, 2),)))) && push!(p, "an array of the wrong length was taken")
end

# `op`, `detail`: held as bytes up to 5.1.0 in C, with these.
probe("what_the_bytes_had") do p
    o = filled(G.op, G.op_fill)
    q = G.setproperties(o; type = 6, regs = (G.GREEN, G.BLUE), at = C_NULL)
    want(p, "op_check", G.op_check(Ref(q)), 1)
    occursin("setproperty", refused(() -> (o.type = 3))) || push!(p, "o.type = 3: " * refused(() -> (o.type = 3)))
    lang == "c" || return
    want(p, "op._data", collect(o._data), collect(reinterpret(UInt8, [o])))
    want(p, "op(bytes)", G.op(o._data), o)
    d = filled(G.detail, G.detail_fill)
    want(p, "detail", (d.groups, d.writeback, Int.(d.sh.regs)), ((1, 2, 3), 1, (3, 1)))
    want(p, "detail_check", G.detail_check(Ref(G.setproperties(d; writeback = 9, arm = G.pal_make()))), 1)
    want(p, "detail_check, with", G.detail_check(Ref(G.with(d; writeback = 9, arm = G.pal_make()))), 1)
end

# Not a check: the time of one read, for the log.
# An array of records out of records in memory, so nothing is hoisted.
function sweep(v, n)
    s = 0
    for k in 1:n
        l = @inbounds v[(k & 1023) + 1]
        s += l.p[(k & 1) + 1].y
    end
    return s
end
let v = [G.setproperty(filled(G.line, G.line_fill), :type, i) for i in 1:1024]
    sweep(v, 10)
    println("READ_NS ", round((@elapsed sweep(v, 10^7)) / 1e7 * 1e9; digits = 2), " alloc ", @allocated(sweep(v, 10^5)))
end
println("PROBE_DONE")
