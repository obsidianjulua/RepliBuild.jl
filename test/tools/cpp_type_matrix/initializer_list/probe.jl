include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()

const I = "std::initializer_list<int>"
case(I, "make") do
    v = Cint[1, 2, 3, 4]
    GC.@preserve v works(M.il_sum(M.initializer_list_int(pointer(v), length(v))), 10, "built by hand from pointer(v) and its length; the caller keeps the Vector alive")
end
case(I, "takes a Julia Vector") do
    takes(10, "a Vector{Cint}") do
        M.il_sum(Cint[1, 2, 3, 4])
    end
end
case(I, "pass by value") do
    v = Cint[5, 6]
    GC.@preserve v works(M.il_sum(M.initializer_list_int(pointer(v), 2)), 11)
end
case(I, "pass by reference") do
    v = Cint[5, 6, 7]
    GC.@preserve v works(M.il_count(Ref(M.initializer_list_int(pointer(v), 3))), 3)
end

const D = "std::initializer_list<double>"
case(D, "pass by value") do
    v = [0.5, 1.5]
    GC.@preserve v works(M.il_sumd(M.initializer_list_double(pointer(v), 2)), 2.0)
end
case(I, "takes a Julia Tuple") do
    takes((10, 3), "a tuple, by value and by reference") do
        (M.il_sum((1, 2, 3, 4)), M.il_count((7, 8, 9)))
    end
end
case(D, "takes a Julia Vector") do
    takes(2.5, "a Vector{Float64}") do
        M.il_sumd([0.5, 2.0])
    end
end

const IS = "std::initializer_list<std::string>"
case(IS, "pass by value") do
    works((M.il_chars(["alpha", "bé"]), M.il_chars(("a", "bc"))), (8, 3), "a Vector{String}, a tuple of strings")
end
const IN = "std::initializer_list<std::initializer_list<int>>"
case(IN, "pass by value") do
    works(M.il_nested([[1, 2, 3], Int[], [4]]), 18, "vectors in a vector, of any lengths")
end
const IP = "std::initializer_list<std::pair<const std::string, int>>"
case(IP, "pass by value") do
    works(M.il_pairs(["a" => 1, "bcd" => 2]), 7, "Pairs, as a C++ map is written")
end
const IB = "std::initializer_list<std::shared_ptr<IBox>>"
case(IB, "pass by value") do
    a = M.il_box(11); b = M.il_box(22)
    works((M.il_boxes([a, b]), M.il_boxes([a])), (33, 11), "objects the library returned, which stay the caller's")
end
const IC = "std::initializer_list<std::complex<double>>"
case(IC, "pass by value") do
    works(M.il_complex([1.5 + 2im, 3]), 6.5, "a Vector of Julia Complex")
end
const BG = "a class made from a list, Bag{10, 20}"
case(BG, "make") do
    works((M.Bag_total(M.ManagedBag((10, 20))), M.Bag_total(M.ManagedBag([1, 2, 3]))), (30, 6), "`M.ManagedBag((10, 20))`")
end
done()
