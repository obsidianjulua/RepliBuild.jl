include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()
const RB = M.RepliBuild                 # what `using RepliBuild` gives a user

# A member of a live object, read with `RepliBuild.member` and written with
# `RepliBuild.setmember!`. Every case starts from an object of its own
# (`rec_make`, held by Julia) but the ones that say otherwise, and a write is
# checked by the library (`rec_text`), never by reading it back.
rec() = fn(:rec_make)()
said(r, m) = fn(:rec_text)(r, String(m))

function reads(type, m::Symbol, want, note = "")
    case("a $type member", "read") do
        works(RB.member(rec(), m), want, note)
    end
end
function writes(type, m::Symbol, x, text, note = "")
    case("a $type member", "written") do
        r = rec()
        RB.setmember!(r, m, x)
        works(said(r, m), text, note)
    end
end
# Where the manual says a write is refused: REFUSED only when it is, and the
# member is still what it was.
function refuses(type, m::Symbol, x)
    case("a $type member", "written") do
        r = rec()
        before = said(r, m)
        e = try RB.setmember!(r, m, x); nothing catch err; err end
        e === nothing && return works(said(r, m), before, "setmember! returned")
        e isa ArgumentError || throw(e)
        said(r, m) == before ? "REFUSED " * sprint(showerror, e) : "WRONG refused, and the member changed to $(said(r, m))"
    end
end

# Does a member take the plain Julia value of its type? `setmember!` answers a
# value it does not take with an ArgumentError naming the type it does.
function sets(r, m::Symbol, x, text)
    try
        RB.setmember!(r, m, x)
    catch e
        (e isa ArgumentError && occursin("was given for", sprint(showerror, e))) || rethrow()
        return "NOT TAKEN a $(describe(x)): " * sprint(showerror, e)
    end
    return works(said(r, m), text, "a $(describe(x))")
end

reads("int", :plain, Cint(7))
writes("int", :plain, 8, "8")
reads("enum class", :level, M.High)
writes("enum class", :level, M.Low, "1")
reads("double[3]", :raw, (0.0, 2.5, 0.0), "a tuple")
writes("double[3]", :raw, (1.0, 2.0, 3.5), "1 2 3.5", "from a tuple")
reads("std::string", :name, "a name longer than the short buffer")
writes("std::string", :name, "né", "né")
reads("std::string_view", :view, "viewed", "a String")
refuses("std::string_view", :view, "other")
reads("std::vector<int>", :numbers, Cint[1, 2, 3], "a Vector, a copy")
writes("std::vector<int>", :numbers, 1:4, "1 2 3 4 ", "from a range")
reads("std::vector<std::string>", :tags, ["x", "yy"])
writes("std::vector<std::string>", :tags, ["p", "q", "r"], "p q r ")
case("a std::vector<Part> member", "read") do
    works([(p.id, p.weight) for p in RB.member(rec(), :parts)], [(Cint(1), 0.5), (Cint(2), 1.5)], "a Vector of the wrapper's struct")
end
case("a std::vector<Part> member", "written") do
    r = rec()
    RB.setmember!(r, :parts, [M.setproperties(M.Part(); id = 9, weight = 0.25)])
    works(said(r, :parts), "9:0.25 ", "a Vector of the wrapper's struct")
end
reads("std::map<std::string, int>", :attrs, Dict{String,Int32}("one" => 1, "two" => 2), "a Dict")
writes("std::map<std::string, int>", :attrs, Dict("POSITION" => 0), "POSITION:0 ")
reads("std::set<int>", :ids, Set{Int32}([4, 6]), "a Set")
writes("std::set<int>", :ids, Set([9, 8]), "8 9 ")
reads("std::deque<int>", :queue, Cint[8, 9], "a Vector")
writes("std::deque<int>", :queue, [1, 2], "1 2 ")
reads("std::optional<std::string>", :note, "noted")
writes("std::optional<std::string>", :note, nothing, "(none)", "`nothing`")
reads("std::variant<int, std::string>", :choice, "text", "the value it holds")
writes("std::variant<int, std::string>", :choice, 5, "5")
case("a std::array<int, 3> member", "read") do
    # The manual: such a member is the wrapper's struct, read through `convert`.
    x = RB.member(rec(), :dims)
    works(x isa Tuple ? x : convert(NTuple{3, Cint}, x), Cint.((1, 2, 3)), "a $(describe(x))" * (x isa Tuple ? "" : ", read through `convert(NTuple{3,Cint}, x)`"))
end
case("a std::array<int, 3> member", "written") do
    r = rec()
    T = typeof(RB.member(r, :dims))
    RB.setmember!(r, :dims, T <: Tuple ? Cint.((4, 5, 6)) : T((4, 5, 6)))
    works(said(r, :dims), "4 5 6", "a $(describe(T((4, 5, 6))))")
end
case("a std::array<int, 3> member", "takes a Julia Tuple") do
    r = rec()
    sets(r, :dims, Cint.((4, 5, 6)), "4 5 6")
end
case("a std::complex<double> member", "read") do
    x = RB.member(rec(), :z)
    works(x isa Complex ? x : x._M_value, 1.0 - 2.0im, "a $(describe(x))")
end
case("a std::complex<double> member", "written") do
    r = rec()
    RB.setmember!(r, :z, M.complex_double(3.0 + 4.0im))
    works(said(r, :z), "3 4", "the wrapper's struct, from a ComplexF64")
end
case("a std::complex<double> member", "takes a Julia Complex") do
    sets(rec(), :z, 3.0 + 4.0im, "3 4")
end
case("a std::pair<int, double> member", "written") do
    r = rec()
    RB.setmember!(r, :pr, M.setproperties(M.pair_int_double(); first = 1, second = 2.5))
    works(said(r, :pr), "1 2.5", "the wrapper's struct")
end
case("a std::pair<int, double> member", "takes a Julia Pair") do
    sets(rec(), :pr, Cint(1) => 2.5, "1 2.5")
end
case("a std::pair<int, double> member", "read") do
    p = RB.member(rec(), :pr)
    works((p.first, p.second), (Cint(3), 4.5), "a $(describe(p))")
end
case("a std::pair<std::string, int> member", "read") do
    r = rec()
    p = RB.member(r, :spr)
    works((RB.member(r, :spr, :first), RB.member(r, :spr, :second)), ("key", Cint(5)), "`member(r, :spr, :first)`")
end
case("a std::pair<std::string, int> member", "written") do
    r = rec()
    RB.setmember!(r, :spr, :first, "other")
    works(said(r, :spr), "other 5", "`setmember!(r, :spr, :first, \"other\")`")
end
case("a std::tuple<int, std::string> member", "read") do
    r = rec()
    t = RB.member(r, :tup)
    t isa Tuple && return works(t, (Cint(6), "six"), "a Tuple")
    els = [RB.member(r, :tup, f) for f in fieldnames(typeof(t)) if !startswith(string(f), "_pad")]
    works(els, Any["six", Cint(6)], "one element at a time, by the library's internal field names, last first (`member(r, :tup, :_M_head_impl)`); `member(r, :tup)` is the wrapper's struct, not a Tuple")
end
case("a std::vector<bool> member", "read") do
    x = RB.member(rec(), :bits)
    x == [true, false, true] ? "WORKS" : noway("the manual lists it among what is not converted: a $(describe(x))")
end
case("a std::wstring member", "read") do
    works(RB.member(rec(), :wide), "wide", "a Julia String")
end
case("a std::wstring member", "written") do
    r = rec()
    RB.setmember!(r, :wide, "wïde 😀")
    x = RB.member(r, :wide)
    RB.setmember!(r, :wide, "wide")
    works(x, "wïde 😀", "`RepliBuild.setmember!`")
end
case("a std::function<int(int)> member", "read") do
    x = RB.member(rec(), :fn)
    applicable(x, 1) ? works(x(1), 2) : noway("the manual: a std::function member reads as bytes: a $(describe(x))")
end
case("a std::shared_ptr<Part> member", "read") do
    r = rec()
    p = RB.member(r, :shared)
    GC.@preserve r works((unsafe_load(p).id, M.part_id(p)), (Cint(21), 21), "a $(describe(p)), the object it holds")
end
case("a std::shared_ptr<Part> member", "written") do
    r = rec()
    e = try RB.setmember!(r, :shared, nothing); nothing catch err; err end
    e isa ArgumentError ? "REFUSED " * sprint(showerror, e) : e === nothing ? works(said(r, :shared), "21", "setmember! returned") : throw(e)
end

const NEST = "a struct member, and what is in it"
case(NEST, "read") do
    r = rec()
    works((RB.member(r, :inner, :text), RB.member(r, :inner, :n)), ("inside", Cint(12)), "`member(r, :inner, :text)`")
end
case(NEST, "written") do
    r = rec()
    RB.setmember!(r, :inner, :text, "new")
    works(said(r, "inner.text"), "new", "`setmember!(r, :inner, :text, \"new\")`")
end

# In place, with no copy.
case("a std::vector<int> member", "read in place") do
    r = rec()
    v = RB.elements(r, :numbers)
    v[2] = 50
    works((length(v), v[2], said(r, :numbers)), (3, Cint(50), "1 50 3 "), "`RepliBuild.elements(r, :numbers)`, written too")
end
case("a std::vector<Part> member", "read in place") do
    r = rec()
    v = RB.elements(r, :parts)
    works([p.id for p in v], Cint[1, 2])
end
case("a std::map<std::string, int> member", "read in place") do
    m = RB.elements(rec(), :attrs)
    works((m["two"], haskey(m, "six")), (Cint(2), false), "`RepliBuild.elements(r, :attrs)`")
end

# The address, for a function that takes the member itself.
case("a std::string member", "its address") do
    r = rec()
    GC.@preserve r M.str_add(RB.memberptr(r, :name), "!")
    works(said(r, :name), "a name longer than the short buffer!", "`RepliBuild.memberptr(r, :name)`, at a std::string&")
end
case("a std::vector<int> member", "its address") do
    r = rec()
    p = RB.memberptr(r, :numbers)
    GC.@preserve r works(M.vec_len(p), 3, "a $(describe(p)), at a const std::vector<int>&")
end

# An object the library owns, by its pointer, whose members cannot be copied.
case("a std::vector<int> member", "through the library's pointer") do
    p = M.rec_global()
    RB.setmember!(p, :numbers, [5])
    works((RB.member(p, :numbers), said(p, :numbers)), (Cint[5], "5 "), "a $(describe(p))")
end
const AT = "a std::atomic<int> member"
case(AT, "read") do
    j = M.job_global()
    works(RB.member(j, :count), M.job_count(j), "the value, loaded")
end
case(AT, "written") do
    j = M.job_global()
    RB.setmember!(j, :count, 5)
    works(M.job_count(j), 5, "stored")
end
case("a std::unique_ptr<Part> member", "read") do
    j = M.job_global()
    p = RB.member(j, :owned)
    works((M.part_id(p), RB.member(j, :none)), (31, nothing), "a $(describe(p)), or `nothing` when empty")
end
case("a std::vector<std::unique_ptr<Part>> member", "read in place") do
    # The manual: a container whose elements C++ cannot copy is not converted;
    # and a smart pointer in a container read in place is the address it holds.
    v = try
        RB.elements(M.job_global(), :many)
    catch e
        e isa ArgumentError || rethrow()
        return "REFUSED " * sprint(showerror, e)
    end
    works([M.part_id(p) for p in v], [1, 2], "`RepliBuild.elements(j, :many)`: a pointer to each object")
end
case("a std::mutex member", "its address") do
    j = M.job_global()
    p = RB.memberptr(j, :mx)
    works(M.mx_try(p), 1, "a $(describe(p)), at a std::mutex&")
end
case("a const int member", "read") do
    works(RB.member(M.job_global(), :fixed), Cint(11))
end
case("a const int member", "written") do
    j = M.job_global()
    e = try RB.setmember!(j, :fixed, 12); nothing catch err; err end
    e isa ArgumentError ? "REFUSED " * sprint(showerror, e) : e === nothing ? "WRONG a const member was written" : throw(e)
end
case("a Part& member", "its address") do
    p = RB.memberptr(M.job_global(), :chosen)
    works(M.part_id(p), 41, "what the reference refers to, a $(describe(p))")
end
done()
