include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()

# The C++ object itself: `<name>_held` (the ABI tag is part of the name before it).
held(name) = getfield(M, Symbol(nameof(fn(name)), :_held))

const W = "std::wstring"
case(W, "make") do
    s = M.std_wstring("aé😀")
    works((M.ws_len(s), String(s)), (3, "aé😀"), "`M.std_wstring(text)`, one that lasts")
end
case(W, "takes a Julia String") do
    takes(3, "a Julia String") do
        M.ws_len("abc")
    end
end
case(W, "return by value") do
    works(fn(:ws_make)(3), "www", "a Julia String; the C++ object under `_held`")
end
case(W, "return by value") do
    # Enough characters to be on the heap.
    works(fn(:ws_make)(40), "w"^40, "40 characters")
end
case(W, "pass by reference") do
    r = held(:ws_make)(3)
    works(M.ws_len(Ref(r)), 3, "Ref of the object the library returned")
end
case(W, "intact after the return") do
    # A short string keeps its characters inside itself; the library checks
    # that the copy Julia holds still does.
    r = held(:ws_make)(3)
    intact(M.ws_intact_self(), M.ws_intact(Ref(r)), 1)
end

const U = "std::u16string"
case(U, "return by value") do
    works((fn(:u16_make)(4), M.u16_len("a😀")), ("xxxx", 3), "a Julia String, and one is taken")
end
case(U, "intact after the return") do
    r = held(:u16_make)(4)
    intact(M.u16_intact_self(), M.u16_intact(Ref(r)), 1)
end

const U8 = "std::u8string"
case(U8, "return by value") do
    r = fn(:u8_make)(2)
    works(r, "xx", "a Julia String")
end
done()
