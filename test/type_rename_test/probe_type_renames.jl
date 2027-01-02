# Subprocess probe for test_type_renames_live.jl: every type called under the
# name `[wrap.rename_types]` gave it, compared to what C or C++ answers. Prints
# one "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_type_renames.jl <wrapper_path> <c|cpp>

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

if language == "c"
    probe("by_value") do p
        l = M.rc_loop_make(6)
        check(p, "typeof", typeof(l), M.Loop)
        check(p, "fields", (l.ticks, l.at), (6, 3.0))
        check(p, "rc_loop_ticks", M.rc_loop_ticks(Ref(M.Loop(9, 1.0))), 9)
        check(p, "typedef name", M.rc_loop_t, M.Loop)
        check(p, "struct_size", M.struct_size(:Loop), sizeof(M.Loop))
    end
    probe("enum") do p
        check(p, "other", M.rc_kind_other(M.RC_ONE), M.RC_TWO)
        check(p, "typeof", typeof(M.RC_TWO), M.Kind)
    end
    probe("union") do p
        u = M.rc_any_of(2.5)
        check(p, "typeof", typeof(u), M.AnyValue)
        check(p, "read back", M.rc_any_d(Ref(u)), 2.5)
        check(p, "accessor", M.get_AnyValue_d(u), 2.5)
    end
    probe("handle") do p
        h = M.rc_open(41)
        check(p, "typeof", typeof(h), Ptr{M.Handle})
        check(p, "id", M.rc_id(h), 41)
    end
    probe("pointers") do p
        check(p, "fields", fieldtypes(M.Node)[1:3], (Ptr{M.Node}, Ptr{M.Handle}, Cint))
        tail = Ref(M.Node(C_NULL, C_NULL, 4))
        GC.@preserve tail check(p, "sum", M.rc_node_sum(Ref(M.Node(Base.unsafe_convert(Ptr{M.Node}, tail), C_NULL, 3))), 7)
    end
    probe("held") do p
        h = M.rc_holder(M.Loop(7, 0.0), M.RC_TWO)
        check(p, "sum", M.rc_holder_sum(h), 9)
        check(p, "typeof(h.loop)", typeof(h.loop), M.Loop)
    end
else
    probe("record") do p
        a = M.Pt(1.0, 2.0)
        check(p, "sum", M.Pt_sum(Ref(a)), 3.0)
        b = M.Pt_scaled(Ref(a), 2.0)
        check(p, "typeof(scaled)", typeof(b), M.Pt)
        check(p, "scaled", (b.x, b.y), (2.0, 4.0))
        check(p, "+", M.Pt_operatorplus(Ref(a), Ref(b)).y, 6.0)
        check(p, "total", M.rn_total([a, b]), 9.0)
    end
    probe("vector_maker") do p
        v = M.std_vector_Pt([M.Pt(1.0, 1.0), M.Pt(2.0, 3.0)])
        check(p, "total", M.rn_total(v), 7.0)
        kept = RepliBuild.elements(M.rn_kept_points())
        check(p, "typeof(element)", typeof(kept[1]), M.Pt)
    end
    probe("statics") do p
        check(p, "dims", M.Pt_dims(), 2)
        check(p, "made", M.Pt_made(), 7)
        check(p, "constant", M.Pt_kSides, 2)
    end
    probe("made_with_new") do p
        before = M.rn_engines_alive()
        e = M.ManagedMotor(5)
        check(p, "alive", M.rn_engines_alive(), before + 1)
        check(p, "power", M.Motor_power(e), 5)
        M.Motor_set_label(e, "v8")
        check(p, "label", M.rn_ask(e), 5)
        part = M.Motor_part(e)
        check(p, "nested", (typeof(part), M.rn_Engine_Part_twice(Ref(part))), (M.Part, 10))
        j = M.ManagedMotor(5; power = () -> 77)
        check(p, "virtual function in Julia", M.rn_ask(j), 77)
        RepliBuild.release!(j); RepliBuild.release!(e)
        check(p, "ended", M.rn_engines_alive(), before)
    end
    probe("derived") do p
        t = M.ManagedTurbo(3)
        check(p, "through the base", M.rn_ask(t), 30)
        check(p, "upcast", M.rn_ask(M.Turbo_as_Motor(t)), 30)
        RepliBuild.release!(t)
    end
    probe("template") do p
        g = M.rn_ramp()
        check(p, "typeof", typeof(g), M.Board)
        r = Ref(g)
        check(p, "at", M.Board_at(r, 3), 3)
        M.Board_put(r, 0, 10)
        check(p, "total", M.rn_grid_total(r), 16)
    end
    probe("enum") do p
        check(p, "next", M.rn_next(M.Off), M.Fast)
        check(p, "typeof", typeof(M.Fast), M.Speed)
        check(p, "value", M.rn_mode_value(M.Speed(3)), 3)
    end
    # One name for two C++ types gives neither a maker; a name each gives both one.
    probe("functions") do p
        seen = Int[]
        note(q) = (push!(seen, unsafe_load(Ptr{Cint}(q))); nothing)
        M.rn_visit(M.VisitItem(note))
        M.rn_take(M.TakeItem(note))
        check(p, "called with", seen, [5, 6])
        M.rn_visit(note)
        check(p, "a Julia function still goes there", last(seen), 5)
        for T in (M.VisitItem, M.TakeItem)
            check(p, "call syntax on Ptr{$T}", hasmethod(Ptr{T}(0), Tuple{Ptr{Cvoid}}), true)
        end
    end
    probe("pointers") do p
        check(p, "fields", fieldtypes(M.Chain)[1:3], (Ptr{M.Chain}, Ptr{M.Secret}, Cint))
        tail = Ref(M.Chain(C_NULL, C_NULL, 4))
        GC.@preserve tail check(p, "sum", M.rn_link_sum(Ref(M.Chain(Base.unsafe_convert(Ptr{M.Chain}, tail), C_NULL, 3))), 7)
    end
    probe("named_like_julias") do p
        s = M.rn_widen(4)
        check(p, "typeof", typeof(s), M.Span)
        check(p, "spread", M.Span_spread(Ref(s)), 8)
    end
    probe("tables") do p
        check(p, "struct_size", M.struct_size(:Pt), 16)
        check(p, "member_offset", M.member_offset(:Pt, :y), 8)
        check(p, "sizeof", M.struct_size(:Board), sizeof(M.Board))
        for old in (:Point, :Engine, :ManagedEngine, :Grid_int_4, :Mode, :function_void_rn_Item, :rn_Point, :rn_Point_sum, :c_Int16)
            check(p, "isdefined $old", isdefined(M, old), false)
        end
    end
end
println("PROBE_DONE")
