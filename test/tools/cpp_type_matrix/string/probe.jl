include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()
const T = "std::string"

case(T, "make") do
    works(M.str_len_ref("héllo"), 6, "a Julia String is taken where a std::string is")
end
case(T, "pass by value") do
    works((M.str_len_val("hello"), M.str_len_val("")), (5, 0))
end
case(T, "pass by reference") do
    works(M.str_len_ref("hello"), 5, "const std::string&")
end
case(T, "return by value") do
    works(fn(:str_make)(3), "aaa", "a Julia String")
end
case(T, "return by value") do
    # Longer than any short-string buffer, so the characters are on the heap.
    works(fn(:str_make)(100), "a"^100, "100 characters")
end
case(T, "return by reference") do
    works(fn(:str_global)(), "global text", "const std::string& is a Julia String, read where the library keeps it")
end
case(T, "return by reference") do
    # The address is still there, under `<name>_ptr`, and goes back where a string is taken.
    p = getfield(M, Symbol(nameof(fn(:str_global)), :_ptr))()
    works((p isa Ptr, M.str_len_ref(p)), (true, 11), "`str_global_ptr`-style sibling: the library's own object, by its address")
end
case(T, "return by reference") do
    p = fn(:str_global_ptr)()
    opaque(M.str_len_ref(p), 11, "std::string* comes back as a $(describe(p))")
end

case(T, "return by reference") do
    p = fn(:str_global_ref)()
    opaque(M.str_len_ref(p), 11, "std::string&, not const, comes back as a $(describe(p))")
end
case(T, "kept by the library, called later") do
    s = M.std_string("kept by the library, longer than the short buffer")
    M.str_keep(s)
    GC.gc()
    GC.@preserve s works(M.str_kept_len(), length(s), "`M.std_string(text)`, one that lasts")
end

# A std::string the function writes into: the manual says to pass a string made
# with `std_string`. `create_std_basic_string_char()` is the other a user can
# make, for a [types] templates entry.
const W = "std::string& (written by the function)"
case(W, "make") do
    s = M.std_string("ab")
    M.str_append(s, "cde")
    works((String(s), s == "abcde", length(s)), ("abcde", true, 5), "`M.std_string(\"ab\")`, which the library changes and Julia reads")
end
case(W, "make") do
    s = M.create_std_basic_string_char()
    M.str_append(s, "abc")
    works(String(s), "abc", "create_std_basic_string_char(), a CppString; filled by the library, read back with String(s)")
end
case(W, "an empty CppString reads back as \"\"") do
    works(String(M.create_std_basic_string_char()), "")
end
case(W, "pass by reference") do
    s = M.create_std_basic_string_char()
    M.str_append(s, "abc"); M.str_append(s, "de")
    works((String(s), length(s)), ("abcde", 5), "through a CppString")
end
case(W, "takes a Julia String") do
    # A String cannot be written: a `Ref` of one is the natural value.
    r = Ref("abc")
    takes("abcde", "a `Ref` of a Julia String, which holds what the function left") do
        M.str_append(r, "de")
        r[]
    end
end
case(W, "pass by value") do
    s = M.create_std_basic_string_char(); M.str_append(s, "abcd")
    works((M.str_len_val(s), M.str_len_val(s)), (4, 4), "a CppString, passed twice")
end
const R = "a record with a std::string member"
const RB = M.RepliBuild              # the wrapper's own: a probe loads nothing else
case(R, "return by reference") do
    p = M.strrec_global()
    works((RB.member(p, :name), RB.member(p, :id)), ("a member of a record the library owns", Cint(5)),
          "a pointer to one the library owns: `RepliBuild.member(p, :name)` is a Julia String")
end
case(R, "return by value") do
    r = fn(:strrec_make)(3, "ann")
    r isa RB.CxxObjects.Owned ?
        works((r.name, r.id), ("ann", Cint(3)), "held where C++ built it; `r.name` is a Julia String") :
        opaque(r.id, Cint(3), "the record is defined in a source file, so the wrapper does not hold it: `name` is the string's bytes, a $(describe(r.name))")
end
case(R, "written from Julia") do
    p = M.strrec_global()
    RB.setmember!(p, :name, "new")
    works((RB.member(p, :name), RB.member(p, :id)), ("new", Cint(5)), "`RepliBuild.setmember!(p, :name, \"new\")`")
end
done()
