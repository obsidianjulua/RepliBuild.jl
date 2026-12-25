include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()
const T = "std::string_view"
const SV = M.basic_string_view_char_std_char_traits_char

# A view over a Julia string, built field by field: the length, then the pointer.
view_of(s::String) = SV(ncodeunits(s), pointer(s))
text_of(v) = unsafe_string(v._M_str, v._M_len)

case(T, "make") do
    s = "hello"
    GC.@preserve s works(M.sv_len(view_of(s)), 5, "built by hand from pointer(s) and its length; the caller keeps the String alive")
end
case(T, "takes a Julia String") do
    takes(5, "a Julia String") do
        M.sv_len("hello")
    end
end
case(T, "takes a Julia String") do
    takes((5, 3, 5), "a Julia String, by reference, with a NUL inside, and a SubString") do
        (M.sv_len_ref("hello"), M.sv_len("a\0b"), M.sv_len(SubString("hello world", 1, 5)))
    end
end
case(T, "pass by value") do
    s = "hello"
    GC.@preserve s works((M.sv_len(view_of(s)), Char(M.sv_at(view_of(s), 1))), (5, 'e'))
end
case(T, "pass by reference") do
    s = "hello"
    GC.@preserve s works(M.sv_len_ref(Ref(view_of(s))), 5)
end
case(T, "return by value") do
    works((M.sv_literal(), text_of(M.sv_literal_struct())), ("literal", "literal"), "a String; the view itself under `_struct`")
end
case(T, "return by value") do
    s = "hello"
    GC.@preserve s works((M.sv_tail(s, 2), M.sv_tail(view_of(s), 2)), ("lo", "lo"), "a view into the caller's String, read as text")
end
case(T, "return by reference") do
    works(M.sv_kept(), "kept", "const std::string_view& is a String")
end

const V = "std::vector<std::string_view>"
case(V, "return by value") do
    v = M.svv_make()
    opaque([text_of(x) for x in v], ["one", "three"], "a $(describe(v)): each a pointer and a length, read by hand")
end
case(V, "takes a Julia Vector") do
    takes(5, "a Vector{String}") do
        M.svv_total(["ab", "cde"])
    end
end
case(V, "pass by reference") do
    a = "ab"; b = "cde"
    GC.@preserve a b works(M.svv_total([view_of(a), view_of(b)]), 5, "a Vector of views built by hand")
end
done()
