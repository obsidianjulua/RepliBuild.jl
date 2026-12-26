include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()
const T = "std::filesystem::path"

case(T, "make") do
    works(M.path_len(M.std_filesystem_path("a/b.txt")), 7, "`M.std_filesystem_path(text)`, one that lasts")
end
case(T, "takes a Julia String") do
    takes(7, "a Julia String") do
        M.path_len("a/b.txt")
    end
end
# The C++ object itself: `<name>_held` (the ABI tag is part of the name before it).
held(name) = getfield(M, Symbol(nameof(fn(name)), :_held))
case(T, "return by value") do
    works(fn(:path_make)("a/b.txt"), "a/b.txt", "a Julia String; the C++ object under `_held`")
end
case(T, "pass by reference") do
    p = held(:path_make)("a/b.txt")
    works((M.path_len(p), String(p)), (7, "a/b.txt"), "the object the library returned, whose text `String(p)` reads")
end
case(T, "pass by value") do
    p = held(:path_make)("a/b.txt")
    works(M.path_ext(p), ".txt", "and the std::string it returns is a Julia String")
end
case(T, "pass by value") do
    # A long path: its characters are on the heap.
    long = "dir/" * "x"^60 * ".tar"
    p = held(:path_make)(long)
    works((M.path_len(Ref(p)), M.path_ext(p)), (ncodeunits(long), ".tar"), "68 characters")
end
case(T, "intact after the return") do
    p = held(:path_make)("a/b.txt")
    intact(M.path_intact_self(), M.path_intact(Ref(p)), 1)
end
case(T, "return by value") do
    works(fn(:path_join)("dir", "file.txt"), "dir/file.txt", "operator/ result")
end
done()
