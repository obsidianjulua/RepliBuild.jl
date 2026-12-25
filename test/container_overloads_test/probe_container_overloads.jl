# Subprocess probe for test_container_overloads_live.jl: overloads that take containers
# of different elements, called from Julia with every kind of argument a caller has,
# through the wrapper of container_overloads_test. Each C++ function returns a number
# that says which one ran. A container read as another is a read through a bad pointer,
# so this runs in a child. Prints one "PROBE <case>: PASS|FAIL …" line each, then
# PROBE_DONE.
# Run: julia --project=<RepliBuild> probe_container_overloads.jl <wrapper_path>

using RepliBuild

const M = include(ARGS[1])
const Owned = RepliBuild.CxxObjects.Owned

function probe(f, name)
    verdict = try
        p = String[]
        f(p)
        isempty(p) ? "PASS" : "FAIL " * join(p, "; ")
    catch e
        "FAIL threw " * first(sprint(showerror, e, catch_backtrace()), 900)
    end
    println("PROBE $name: ", replace(verdict, '\n' => " | "))
    flush(stdout)
end
check(p, what, got, want) = isequal(got, want) || push!(p, "$what: got $(repr(got)), want $(repr(want))")
last_seen() = M.co_last_abi_cxx11()

# The number of the function that ran, or how the call was refused: `:both`, the
# refusal that names the functions; `:none`, no method, or none that takes the value.
function ran(f, x)
    try
        return Int(f(x))
    catch e
        s = sprint(showerror, e)
        occursin("FFI Safety Trap", s) && return occursin("None of them is called", s) ? :both : :other
        return e isa Union{MethodError,ArgumentError} && !occursin("ambiguous", s) ? :none : Symbol(first(s, 80))
    end
end
# The constructors: made with `new`, and `which()` says which one it was.
function made(x)
    c = M.ManagedCell(x)
    w = M.co_Cell_which(c)
    RepliBuild.release!(c)
    return w
end
const SETS = (ctor = made, two = M.co_two, all = M.co_all, plain = M.co_plain, text = M.co_text, mapped = M.co_mapped,
              taken = M.co_taken, grown = x -> M.co_grown(x isa Vector ? copy(x) : x))
# A row: what each set gives for the value `x()` makes anew (`&&` moves out of one).
function row(p, what, x; want...)
    for (set, w) in want
        check(p, "$set($what)", ran(getfield(SETS, set), x()), w)
    end
end

held_cells() = M.co_make_cells(2)
const made_cell = M.ManagedCell(1)

probe("a_vector_by_its_elements") do p
    row(p, "Vector of held", held_cells; ctor = 202, two = 202, all = 202, plain = :none, text = 202, mapped = :none, taken = 202, grown = 202)
    row(p, "Vector of Managed", () -> [made_cell, made_cell]; ctor = 202, two = 202, all = 202, text = 202, taken = 202)
    check(p, "the elements", (M.co_all([made_cell]), last_seen()), (Int32(201), "100:1 "))
    row(p, "an empty Vector of held", () -> empty(held_cells()); ctor = 200, two = 200, all = 200, text = 200, taken = 200)
    # The `&&` overload is its own beside another element type's `const&`, and gives way to
    # its own type's (all: 700); bytes stay the `const char*`'s where there is one (text).
    row(p, "Vector{UInt8}", () -> UInt8[1, 2, 0]; ctor = 403, two = 403, all = 703, plain = :none, text = 802, mapped = :none, taken = :none)
    row(p, "Vector{Cint}", () -> Cint[1, 2]; ctor = 502, two = :none, all = 502, plain = 502, text = :none, mapped = 502, taken = 502, grown = 502)
    row(p, "Vector{String}", () -> ["a", "b"]; ctor = 602, two = :none, all = 602, plain = 602, text = :none, taken = :none)
    # The element types pick exactly: nothing is converted.
    row(p, "Vector{Int}", () -> [1, 2]; ctor = :none, two = :none, all = :none, plain = :none, text = :none, taken = :none)
    ints = Cint[1]
    check(p, "a vector the function writes", (M.co_grown(ints), ints), (Int32(501), Cint[1, 99]))
    cells = M.co_make_cells(1)
    check(p, "objects the function writes", (M.co_grown(cells), length(cells), M.co_Cell_number(cells[2])), (Int32(201), 2, Int32(99)))
end

probe("elements_that_pick_neither") do p
    for (what, x) in (("Any[]", () -> Any[]), ("Any[Managed]", () -> Any[made_cell]), ("Union{}[]", () -> Union{}[]))
        row(p, what, x; ctor = :both, two = :both, all = :both, plain = :both, text = :both, taken = :both, grown = :both)
    end
    row(p, "Vector{Real}", () -> Real[1]; ctor = :both, two = :none, all = :both, plain = :none)
    # With one sequence there is nothing to pick.
    check(p, "one_vector(Any[])", M.co_one_vector(Any[]), Int32(200))
    check(p, "one_vector(Any[Managed])", M.co_one_vector(Any[made_cell]), Int32(201))
end

probe("a_dictionary") do p
    one = M.co_make_cells(1)[1]
    row(p, "Dict of held", () -> Dict("a" => one); ctor = 301, two = :none, all = 301, plain = :none, text = 301, mapped = 301, taken = :none)
    row(p, "Dict of Managed", () -> Dict("a" => made_cell); ctor = 301, two = :none, all = 301, plain = :none, text = 301, mapped = 301)
    check(p, "its value", (M.co_all(Dict("k" => made_cell)), last_seen()), (Int32(301), "k=100:1 "))
    row(p, "Dict of numbers", () -> Dict("a" => 1); ctor = :none, all = :none, text = :none, mapped = :none)
end

probe("an_object_by_what_it_is") do p
    # Every vector is 24 bytes to Julia: the C++ type each was built as decides.
    for (what, cells, bytes, ints, strings) in (
            ("held", () -> M.co_make_cells_held(2), () -> M.co_make_bytes_held(2), () -> M.co_make_ints_held(2), () -> M.co_make_strings_abi_cxx11_held(2)),
            ("lasting", () -> M.std_vector_co_Cell([made_cell, made_cell]), () -> M.std_vector_unsigned_char(UInt8[1, 2]),
             () -> M.std_vector_int([1, 2]), () -> M.std_vector_std_string(["a", "b"])))
        row(p, "$what vector<Cell>", cells; ctor = 202, two = 202, all = 202, plain = :both, text = 202, mapped = :none, taken = 202, grown = 202)
        row(p, "$what vector<unsigned char>", bytes; ctor = 402, two = 402, all = 702, plain = :both, text = 402, mapped = :none, taken = :both)
        row(p, "$what vector<int>", ints; ctor = 502, two = :both, all = 502, plain = 502, text = :both, mapped = 502, taken = 502, grown = 502)
        row(p, "$what vector<string>", strings; ctor = 602, two = :both, all = 602, plain = 602, text = :both, taken = :both)
        row(p, "a Ref of a $what vector<Cell>", () -> Ref(cells()); ctor = 202, two = 202, all = 202, text = 202, taken = 202, grown = 202)
    end
    row(p, "held map", () -> M.co_make_named_abi_cxx11_held(); ctor = 302, two = :none, all = 302, text = 302, mapped = 302)
    row(p, "lasting map", () -> M.std_map_std_string_co_Cell(Dict("k" => made_cell)); ctor = 301, all = 301, text = 301, mapped = 301)
    row(p, "a vector<Cell> given away", () -> RepliBuild.move(M.co_make_cells_held(2)); taken = 202)
    grown = M.std_vector_co_Cell([made_cell])
    M.co_grown(grown)
    check(p, "a lasting one is the one written", length(RepliBuild.elements(grown)), 2)
end

probe("a_pointer_and_bytes") do p
    at = M.co_new_cells(2)
    row(p, "a typed pointer", () -> at; ctor = 202, two = 202, all = 202, text = 202, taken = 202)
    M.co_free_cells(at)
    # Nothing says which container an address or bare bytes are of: neither, never one.
    row(p, "C_NULL", () -> C_NULL; ctor = :both, two = :both, all = :both, plain = :both, text = :both, mapped = :both, taken = :both, grown = :both)
    for (what, x) in (("bytes", () -> ntuple(_ -> 0x00, 24)), ("a Ref of bytes", () -> Ref(ntuple(_ -> 0x00, 24))))
        row(p, what, x; ctor = :both, two = :both, all = :both, plain = :both, text = :both, taken = :both, grown = :both)
    end
    for (f, x, names) in ((M.co_two, C_NULL, ("co::two(std::vector<co::Cell", "co::two(std::vector<unsigned char")),
                          (M.co_two, Any[], ("co::two(std::vector<co::Cell", "co::two(std::vector<unsigned char")),
                          (M.co_mapped, C_NULL, ("co::mapped(std::map<", "co::mapped(std::vector<int")))
        e = try f(x); nothing catch e; e end
        check(p, "$f($(typeof(x))) names both", e isa ErrorException && all(s -> occursin(s, e.msg), names), true)
    end
end

probe("what_is_no_container") do p
    row(p, "a number", () -> 5; ctor = 100, two = :none, all = 100, plain = :none, text = :none, mapped = :none)
    row(p, "a string", () -> "abc"; ctor = :none, two = :none, all = :none, plain = :none, text = 803)
    row(p, "a held Cell", () -> held_cells()[1]; two = :none, all = :none, plain = :none, text = :none, mapped = :none)
    row(p, "a Managed", () -> made_cell; ctor = 100, two = :none, all = :none, plain = :none, text = :none, mapped = :none)
end

probe("an_owned_object_as_an_element") do p
    held = M.co_make_cells(1)[1]
    for (what, x, n) in (("held", held, "100:0 "), ("Managed", made_cell, "100:1 "))
        for (f, v, base) in ((M.co_one_vector, [x], 201), (M.co_one_set, Set([x]), 901), (M.co_one_optional, x, 1001), (M.co_one_variant, x, 1101))
            check(p, "$f($what)", (Int(f(v)), last_seen()), (base, n))
        end
        check(p, "one_map($what)", (Int(M.co_one_map(Dict("a" => x))), last_seen()), (301, "a=" * n))
    end
    h = M.ManagedHolder()
    for x in (made_cell, held)
        n = "100:$(M.co_Cell_number(x))"
        RepliBuild.setmember!(h, :cells, [x])
        RepliBuild.setmember!(h, :named, Dict("a" => x))
        RepliBuild.setmember!(h, :sorted, Set([x]))
        RepliBuild.setmember!(h, :maybe, x)
        check(p, "setmember!", M.co_held_in_abi_cxx11(h), "$n | a=$n | $n | $n")
    end
    RepliBuild.release!(h)
end

# `M.co_live()` with nothing of an earlier case left to be collected: what is garbage
# at the first reading would be ended before the second, and the difference wrong.
settled() = (foreach(_ -> GC.gc(true), 1:4); Int(M.co_live()))
@noinline function many_calls()
    cells = [M.ManagedCell(i) for i in 1:3]
    named = Dict("a" => M.ManagedCell(4))
    for _ in 1:20
        for x in (cells, named, M.std_vector_co_Cell(cells), M.co_make_cells_held(2))
            RepliBuild.release!(M.ManagedCell(x))
            M.co_all(x)
        end
        ran(M.co_one_vector, Any[cells[1], 5])      # the second cannot be made: the first is ended
    end
    return (cells, named)
end
probe("every_object_ended_once") do p
    before = settled()
    kept = many_calls()
    check(p, "only the caller's are left", settled() - before, 4)
    foreach(RepliBuild.release!, kept[1])
    foreach(RepliBuild.release!, values(kept[2]))
    check(p, "and then none", settled() - before, 0)
end

println("PROBE_DONE")
