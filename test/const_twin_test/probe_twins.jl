# Subprocess probe for test_const_twins_live.jl: member functions that have a
# form for a const object and a form for one that is not, called from Julia
# through the wrapper of const_twin_test. Prints one
# "PROBE <case>: PASS|FAIL …" line each, then PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_twins.jl <wrapper_path>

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
# libstdc++ tags a function that returns a type naming std::string; libc++ has no tag.
title(t) = (isdefined(M, :tw_Table_title) ? M.tw_Table_title : M.tw_Table_title_abi_cxx11)(t)

const EMPTY = M.tw_shared_empty()

# Every case is called from a compiled function, on a table of its own.
function with_table(f)
    t = M.tw_table_new()
    try
        return f(t)
    finally
        M.tw_table_delete(t)
    end
end

probe("a_missing_key_is_added") do p
    # C++ on a table that is not const: `t.at(5)` adds row 5. From Julia the
    # same, and what comes back is that row, never the shared empty cell.
    with_table() do t
        check(p, "empty at first", M.tw_Table_count(t), Cint(0))
        c = M.tw_Table_at(t, 5)
        check(p, "one row after at(5)", M.tw_Table_count(t), Cint(1))
        c == EMPTY && push!(p, "at(5) gave the shared empty cell")
        check(p, "the same row again", M.tw_Table_at(t, 5), c)
        check(p, "still one row", M.tw_Table_count(t), Cint(1))
    end
end

probe("a_write_goes_to_the_row") do p
    # The failure this guards: a write through what the const form returned
    # went into the one shared cell, and every later missing key read it.
    with_table() do t
        c = M.tw_Table_at(t, 1)
        unsafe_store!(c, M.Cell(41))
        check(p, "read back through the table", M.tw_Table_peek(t, 1), 41)
        check(p, "the shared cell is untouched", unsafe_load(EMPTY).value, 0)
    end
    with_table() do t2
        check(p, "another table's missing key", M.tw_Table_peek(t2, 99), 0)
    end
end

probe("operator_index") do p
    with_table() do t
        c = M.tw_Table_operatorindex(t, 3)
        check(p, "t[3] adds a row", M.tw_Table_count(t), Cint(1))
        c == EMPTY && push!(p, "t[3] gave the shared empty cell")
        # The name operators shared before each had its own stays bound, to the same member.
        check(p, "the older shared name", M.tw_Table_operator(t, 3), c)
        check(p, "and adds too", (M.tw_Table_operator(t, 4); M.tw_Table_count(t)), Cint(2))
    end
end

probe("a_default_argument") do p
    # The short call is the entry point of the form that is not const: it adds
    # the row and sets the default the header gives.
    with_table() do t
        c = M.tw_Table_grow(t, 8)
        check(p, "grow(8) adds", M.tw_Table_count(t), Cint(1))
        check(p, "with the header's default", unsafe_load(c).value, 7)
        check(p, "grow(9, 12)", unsafe_load(M.tw_Table_grow(t, 9, 12)).value, 12)
        check(p, "two rows", M.tw_Table_count(t), Cint(2))
    end
end

probe("a_pair_that_differs_only_in_const") do p
    with_table() do t
        check(p, "first() of an empty table", M.tw_Table_first(t), Ptr{M.Cell}(C_NULL))
        c = M.tw_Table_at(t, 2)
        check(p, "first() is the first row", M.tw_Table_first(t), c)
    end
end

probe("the_const_form_still_gives_a_value") do p
    # Where only the const form gives Julia a value, it is the one called: a
    # number, text, a vector. None of them adds a row.
    with_table() do t
        M.tw_Table_at(t, 6)
        check(p, "peek is a number", M.tw_Table_peek(t, 6), 0)
        check(p, "peek of a missing key adds nothing", (M.tw_Table_peek(t, 77), M.tw_Table_count(t)), (0, Cint(1)))
        check(p, "title is text", title(t), "untitled")
        check(p, "keys is a vector", M.tw_Table_keys(t), Cint[6])
    end
end

probe("a_member_function_template") do p
    # C++ on a table that is not const: `t.slot(3)` and `t.value(4)` add the
    # row (yaml-cpp's `m[1] = 5`).
    with_table() do t
        s = M.tw_Table_slot_int(t, Ref(Cint(3)))
        check(p, "slot(3) adds", M.tw_Table_count(t), Cint(1))
        s.cell == C_NULL && push!(p, "slot(3) gave no cell")
        r = M.tw_Table_value_int(t, Ref(Cint(4)))
        check(p, "value(4) adds", M.tw_Table_count(t), Cint(2))
        unsafe_store!(r, 23)
        check(p, "a write through value(4)", M.tw_Table_peek(t, 4), 23)
    end
end

probe("a_parameter_by_value_beside_by_const_ref") do p
    # `named(std::string)` adds the name; `named(const std::string&) const` does not.
    with_table() do t
        c = M.tw_Table_named(t, "x")
        check(p, "named(\"x\") adds", M.tw_Table_named_count(t), Cint(1))
        c == EMPTY && push!(p, "named(\"x\") gave the shared empty cell")
        check(p, "the same cell again", M.tw_Table_named(t, "x"), c)
        check(p, "still one name", M.tw_Table_named_count(t), Cint(1))
    end
end

probe("two_records_returned") do p
    # `Iter begin()` beside `ConstIter begin() const`: C++ calls the first.
    with_table() do t
        c = M.tw_Table_at(t, 1)
        b = M.tw_Table_begin(t)
        b isa M.Iter || push!(p, "begin() gave a $(typeof(b))")
        check(p, "the form", b.form, Cint(1))
        check(p, "the first row", Ptr{M.Cell}(b.cell), c)
    end
end

probe("a_scalar_beside_a_proxy") do p
    # `bool flag(int) const` beside `Bit flag(int)`: Julia gets the Bool,
    # which reads without adding a row.
    with_table() do t
        f = M.tw_Table_flag(t, 3)
        f isa Bool || push!(p, "flag(3) gave a $(typeof(f))")
        check(p, "a missing row is false", f, false)
        check(p, "and is not added", M.tw_Table_count(t), Cint(0))
        unsafe_store!(M.tw_Table_at(t, 3), M.Cell(1))
        check(p, "a set row is true", M.tw_Table_flag(t, 3), true)
    end
end

probe("many_calls_with_collections") do p
    with_table() do t
        for i in 1:40
            M.tw_Table_at(t, i)
            i % 10 == 0 && GC.gc()
        end
        check(p, "forty rows", M.tw_Table_count(t), Cint(40))
        check(p, "their keys", M.tw_Table_keys(t), collect(Cint, 1:40))
    end
end

println("PROBE_DONE")
