# Subprocess probe for test_scoped_names_live.jl: the types of scoped_names_test
# that share a bare name, each called from Julia through the wrapper. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_scoped_names.jl <wrapper_path>

using RepliBuild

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
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")

# Every case runs in a compiled function (the `do` block), on a Directory of its own.
function with_directory(f, id)
    d = M.sn_directory_new(id)
    try
        return f(d)
    finally
        M.sn_directory_delete(d)
    end
end

probe("two_classes_two_types") do p
    check(p, "distinct", M.sn_Directory_Context !== M.sn_Pad_Context, true)
    check(p, "sizeof", (sizeof(M.sn_Directory_Context), sizeof(M.sn_Pad_Context)), (32, 16))
    check(p, "C++ sizeof", M.sn_sizes(), 32016)                 # 1000 * 32 + 16
    check(p, "fields", fieldnames(M.sn_Pad_Context)[[1, end]], (:fInteractive, :saved))
end

probe("returned_by_value") do p
    with_directory(7) do d
        c = M.sn_dir_context(d)
        check(p, "type", typeof(c), M.sn_Directory_Context)
        check(p, "dir", UInt(c.dir), UInt(d))
        check(p, "active, wait", (c.active, c.wait), (true, false))
        check(p, "prev, next", (UInt(c.prev), UInt(c.next)), (UInt(0), UInt(0)))
    end
    c = M.sn_pad_context(true)
    check(p, "pad type", typeof(c), M.sn_Pad_Context)
    check(p, "fInteractive", c.fInteractive, true)
    check(p, "saved", UInt(c.saved), UInt(0))
end

probe("taken_by_reference") do p
    with_directory(7) do d
        check(p, "depth_of", M.sn_depth_of(Ref(M.sn_dir_context(d))), Int32(70))
    end
    check(p, "is_interactive(true)", M.sn_is_interactive(Ref(M.sn_pad_context(true))), true)
    check(p, "is_interactive(false)", M.sn_is_interactive(Ref(M.sn_pad_context(false))), false)
end

probe("methods_of_each") do p
    with_directory(4) do d
        check(p, "Directory::Context::depth", M.sn_Directory_Context_depth(Ref(M.sn_dir_context(d))), Int32(40))
    end
    check(p, "Pad::Context::interactive", M.sn_Pad_Context_interactive(Ref(M.sn_pad_context(true))), true)
end

probe("two_enums_every_enumerator") do p
    check(p, "types", (typeof(M.kOpen), typeof(M.kDrawn)), (M.sn_Directory_Status, M.sn_Pad_Status))
    check(p, "status_code(kClosed)", M.sn_status_code(M.kClosed), Int32(102))
    check(p, "pad_status_code(kFrozen)", M.sn_pad_status_code(M.kFrozen), Int32(264))
    with_directory(3) do d
        check(p, "Directory::status()", M.sn_Directory_status(d), M.kOpen)
    end
    with_directory(0) do d
        check(p, "Directory::status() closed", M.sn_Directory_status(d), M.kClosed)
    end
end

probe("an_enumerator_both_enums_have") do p
    # Both `Mode`s have `kNone`, with different values. Pad's is the enum 4.6
    # emitted for the name and keeps `kNone`; Directory's, emitted only since
    # the split, is the one prefixed.
    check(p, "dir kNone", M.sn_dir_mode_code(M.sn_Directory_Mode_kNone), Int32(300))
    check(p, "dir kRead", M.sn_dir_mode_code(M.kRead), Int32(301))
    check(p, "pad kNone", M.sn_pad_mode_code(M.kNone), Int32(409))
    check(p, "pad kEdit", M.sn_pad_mode_code(M.kEdit), Int32(404))
    check(p, "pad_mode(0)", M.sn_pad_mode(0), M.kNone)
    check(p, "pad_mode(1)", M.sn_pad_mode(1), M.kEdit)
    check(p, "kNone is Pad's", typeof(M.kNone), M.sn_Pad_Mode)
    check(p, "no sn_Pad_Mode_kNone", isdefined(M, :sn_Pad_Mode_kNone), false)
end

probe("a_split_takes_no_bare_name") do p
    # ROOT's shape: EObjBits had `kCanDelete` before the split; Pad's
    # EStatusBits, emitted only since, repeats it with the same value.
    check(p, "kCanDelete", (typeof(M.kCanDelete), Int(M.kCanDelete)), (M.EObjBits, 1))
    check(p, "kMustCleanup", (typeof(M.kMustCleanup), Int(M.kMustCleanup)), (M.EObjBits, 8))
    check(p, "objbits_code", M.sn_objbits_code(M.kCanDelete), Int32(501))
    check(p, "Pad's, prefixed", M.sn_pad_bits_code(M.sn_Pad_EStatusBits_kCanDelete), Int32(701))
    check(p, "Pad's own", M.sn_pad_bits_code(M.kPadOnly), Int32(732))
    check(p, "Directory's", M.sn_dir_bits_code(M.kAnchor), Int32(664))
    check(p, "EObjBits not prefixed", isdefined(M, :EObjBits_kCanDelete), false)
end

probe("an_old_prefixed_name") do p
    # `kShared` is Tone's and Pad::Mode's: both prefixed, then and now. The
    # old wrapper's `Mode_kShared` names Pad's still.
    check(p, "Mode_kShared", M.Mode_kShared, M.sn_Pad_Mode_kShared)
    check(p, "pad_mode_code", M.sn_pad_mode_code(M.Mode_kShared), Int32(405))
    check(p, "Tone_kShared", M.sn_tone_code(M.Tone_kShared), Int32(801))
    check(p, "exported", Base.isexported(M, :Mode_kShared), true)
end

probe("only_a_member_type_differs") do p
    # ints::Cell holds an int and reals::Cell a float: one Julia type for both
    # passed one of them in the other's registers.
    check(p, "int_row", M.sn_int_row(M.sn_ints_Row(M.sn_ints_Cell(Int32(7)), Int32(3))), Int32(73))
    check(p, "real_row", M.sn_real_row(M.sn_reals_Row(M.sn_reals_Cell(1.5f0), Int32(2))), 5.0f0)
    r = M.sn_make_real_row(2.5f0, 4)
    check(p, "make_real_row", (typeof(r), r.c.v, r.n), (M.sn_reals_Row, 2.5f0, Int32(4)))
end

probe("unnamed_enums_in_classes") do p
    # Directory's and Pad's `enum { … }`: each constant under its class, as C++
    # writes `Directory::kLimit`; the bare name too where it has one value
    # (`kMaxDepth`). `kLimit` is 10 in one and 20 in the other: no bare name.
    check(p, "no bare kLimit", isdefined(M, :kLimit), false)
    check(p, "Directory_kLimit", M.Directory_kLimit, Cint(10))
    check(p, "Pad_kLimit", M.Pad_kLimit, Cint(20))
    check(p, "kMaxDepth", M.kMaxDepth, Cint(64))
    check(p, "Pad_kMaxDepth", M.Pad_kMaxDepth, Cint(64))
    check(p, "Directory_kOnHeap", M.Directory_kOnHeap, Cint(0x01000000))
    check(p, "kOnHeap", M.kOnHeap, Cint(0x01000000))
    check(p, "kBig", M.kBig, Cuint(0x80000000))
    check(p, "dir_limit", M.sn_dir_limit(), Int32(10 + 64 + 1))
    check(p, "pad_big", M.sn_pad_big(), M.kBig)
end

probe("virtual_calls") do p
    # Two virtual classes named `Walker`: the reader of virtual classes keys
    # them by that name, one type info for both; each call takes its own
    # method's slot, and a derived class's override is the one reached.
    w = M.sn_dir_walker()
    check(p, "first", M.sn_Directory_Walker_first(w), Int32(11))
    check(p, "second", M.sn_Directory_Walker_second(w), Int32(12))
    check(p, "override", M.sn_Directory_Walker_second(M.sn_deep_walker()), Int32(22))
    check(p, "pad only", M.sn_Pad_Walker_only(M.sn_pad_walker()), Int32(7))
    check(p, "two types", M.sn_Directory_Walker !== M.sn_Pad_Walker, true)
end

probe("old_names_name_what_they_named") do p
    for (old, new) in ((:Context, :sn_Pad_Context), (:Status, :sn_Pad_Status), (:Mode, :sn_Pad_Mode),
                       (:Cell, :sn_reals_Cell), (:Row, :sn_reals_Row))
        check(p, "$old", getfield(M, old) === getfield(M, new), true)
        check(p, "$old exported", Base.isexported(M, old), true)
    end
    check(p, "kNone exported", Base.isexported(M, :kNone), true)
    # What called right before still does, through the old names.
    check(p, "real_row(Row(Cell(…)))", M.sn_real_row(M.Row(M.Cell(1.5f0), Int32(2))), 5.0f0)
    check(p, "pad_context isa Context", M.sn_pad_context(false) isa M.Context, true)
    check(p, "struct_size", M.struct_size(:Context), 16)
    # Named after a split type: the old pick's `Managed` type and an upcast.
    check(p, "ManagedWalker", M.ManagedWalker === M.Managedsn_Pad_Walker, true)
    check(p, "Combo_as_Context", M.Combo_as_Context === M.Combo_as_sn_Pad_Context, true)
    c = M.sn_combo_new(3)
    check(p, "through the upcast", M.sn_Pad_Context_interactive(M.Combo_as_Context(c)), true)
end
println("PROBE_DONE")
