include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()

const F = "std::function<int(int)>"
twice(x::Cint)::Cint = 2x

case(F, "make") do
    f = M.function_int_int(twice)
    works((M.fn_apply_ref(f, 3), M.fn_apply(f, 4)), (6, 8), "`M.function_int_int(f)` from a Julia function, passed by reference and by value")
end
case(F, "make, then called from Julia") do
    f = M.function_int_int(x -> x + 1)
    works(f(41), 42, "the object `M.function_int_int(f)` made, called with call syntax")
end
case(F, "takes a Julia function") do
    takes(6, "a Julia function, by reference") do
        M.fn_apply_ref(twice, 3)
    end
end
case(F, "takes a Julia function") do
    takes(6, "a Julia function, by value") do
        M.fn_apply(twice, 3)
    end
end
case(F, "takes a @cfunction") do
    takes(6, "a @cfunction pointer") do
        M.fn_apply_ref(@cfunction(twice, Cint, (Cint,)), 3)
    end
end
case(F, "takes a closure") do
    k = 100
    takes(103, "a closure, by reference") do
        M.fn_apply_ref(x -> x + k, 3)
    end
end
case(F, "return by reference") do
    p = M.fn_twice()
    works(p(21), 42, "one the library owns comes back as a $(describe(p)), and is called from Julia")
end
case(F, "pass by value") do
    # C++ passes the address of the caller's object, and so does the wrapper:
    # the function works on the object the pointer names.
    p = M.fn_twice()
    works((M.fn_apply(p, 21), M.fn_apply(p, 4)), (42, 8), "a pointer to one the library owns, passed twice; no copy is made")
end
case(F, "pass by reference") do
    p = M.fn_twice()
    works((M.fn_apply_ref(p, 3), M.fn_empty(p)), (6, 0), "the pointer as the library returned it")
end
case(F, "takes an untyped pointer") do
    # Only a pointer typed as the library returned it: an untyped one is anything.
    takes(6, "a Ptr{Cvoid} to one the library owns") do
        M.fn_apply_ref(Ptr{Cvoid}(M.fn_twice()), 3)
    end
end
case(F, "return by value") do
    r = M.fn_adder(2)
    works((r(5), M.fn_apply_ref(r, 1), M.fn_apply(r, 2)), (7, 3, 4), "held where C++ built it, called from Julia and passed back")
end
case(F, "kept by the library, called later") do
    M.fn_keep(x -> 10x)
    GC.gc(); GC.gc()
    r = (M.fn_call_kept(4), M.fn_call_kept(5))
    M.fn_drop()
    works(r, (40, 50), "a closure the library stored, called after a collection")
end
case(F, "a Julia error in it") do
    e = try M.fn_apply_ref(x -> error("from Julia"), 1); nothing catch err; err end
    (e isa ErrorException && e.msg == "from Julia") ? "WORKS the error the Julia function threw comes back from the call" :
        "WRONG got $(repr(e))"
end
case(F, "an empty one, called") do
    n = M.fn_none()
    e = try n(1); nothing catch err; err end
    (e !== nothing && occursin("bad_function_call", sprint(showerror, e))) ?
        "WORKS a Julia exception naming bad_function_call, not the end of the process" : "WRONG got $(repr(e))"
end

const V = "std::function<void(int)>"
case(V, "pass by reference") do
    seen = Int[]
    takes((3, [0, 1, 2]), "a Julia function") do
        (M.fn_each(i -> push!(seen, i), 3), seen)
    end
end
const D = "std::function<double(double, double)>"
case(D, "pass by reference") do
    takes(5.0, "a Julia function") do
        M.fn_fold(+, 2.0, 3.0)
    end
end

const T = "std::function<std::string(const std::string&)>"
case(T, "pass by reference") do
    takes("<HEY>", "a Julia function given a String, which gives one back") do
        M.fn_decorate(uppercase, "hey")
    end
end
case(T, "return by value") do
    f = M.fn_suffixer("!")
    works((f("hey"), M.fn_decorate(f, "a")), ("hey!", "<a!>"), "held where C++ built it; called from Julia with a String, a String comes back")
end
const W = "std::function<void(std::string&)> (the string is written)"
case(W, "pass by reference") do
    takes(7, "a Julia function given the string's address, which the library's own function writes through") do
        M.fn_fill(s -> M.fn_set(s, "written"))
    end
end

# The comparison: a plain function pointer, which C++ also calls a callback.
const P = "int (*)(int) (a plain function pointer)"
case(P, "make") do
    works(M.fn_plain(@cfunction(twice, Cint, (Cint,)), 21), 42, "@cfunction")
end
case(P, "takes a Julia function") do
    takes(42, "a Julia function") do
        M.fn_plain(twice, 21)
    end
end
done()
