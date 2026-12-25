include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()
const RB = M.RepliBuild                 # what `using RepliBuild` gives a user

# What Julia sees when the library throws: the exception's type and its text.
function thrown(f)
    try
        f()
    catch e
        return (string(nameof(typeof(e))), sprint(showerror, e))
    end
    return ("nothing", "the call returned")
end
caught(f, text) = ((ty, msg) = thrown(f);
    occursin(text, msg) ? "WORKS a Julia $ty carrying the C++ message" :
    ty == "nothing" ? "WRONG the call returned" : "WRONG a Julia $ty without the C++ message: $(first(msg, 120))")

case("std::runtime_error", "thrown") do
    caught(() -> M.ex_runtime(-1), "negative input")
end
case("std::out_of_range", "thrown") do
    caught(() -> M.ex_out_of_range(10), "too large")
end
case("a class derived from std::exception", "thrown") do
    caught(() -> M.ex_custom(0), "my error")
end
case("int (not a std::exception)", "thrown") do
    (ty, msg) = thrown(() -> M.ex_int(0))
    ty == "nothing" ? "WRONG the call returned" : "WORKS a Julia $ty: $(first(msg, 100))"
end
case("std::runtime_error", "the next call after a throw") do
    thrown(() -> M.ex_runtime(-1)); thrown(() -> M.ex_int(0))
    works((M.ex_runtime(3), M.ex_out_of_range(4)), (3, 4))
end

# What a user reads off the exception itself (`e.type`, `e.message`).
function caught_error(f)
    try
        f()
    catch e
        return e
    end
    error("the call returned")
end
case("std::out_of_range", "the class and the message") do
    e = caught_error(() -> M.ex_out_of_range(10))
    works((e isa RB.JITManager.CxxException, e.type, e.message), (true, "std::out_of_range", "too large"), "`e.type` and `e.message`")
end
case("int (not a std::exception)", "the class and the message") do
    e = caught_error(() -> M.ex_int(0))
    works(e.type, "int", "`e.type`; the message: $(e.message)")
end
const X = "the library's own exception class"
case(X, "thrown") do
    e = caught_error(() -> M.ex_coded(0))
    works((e.type, e.message), ("CodedError", "bad code"), "`e.type` and `e.message`")
end
case(X, "the thrown object") do
    e = caught_error(() -> M.ex_coded(0))
    x = RB.exception_object(e, M.CodedError)
    works((x.code, fn(:CodedError_detail)(x)), (Cint(17), "bad code #17"), "`RepliBuild.exception_object(e, M.CodedError)`: a member and a method")
end
case(X, "the thrown object, caught as its base") do
    e = caught_error(() -> M.ex_fine(0))
    b = RB.exception_object(e, M.CodedError)
    x = RB.exception_object(e, M.FineError)
    c = caught_error(() -> M.ex_coded(0))
    works((e.type, fn(:CodedError_detail)(b), x.column, RB.exception_object(c, M.FineError)),
          ("FineError", "bad column #18", Cint(4), nothing), "a derived class's object as either class; `nothing` for a class it is not")
end
case("a class derived from std::exception", "the thrown object") do
    # Declared in a source file, where the manual says there is none to have.
    e = caught_error(() -> M.ex_custom(0))
    try
        x = RB.exception_object(e, M.MyError)
        works(x !== nothing, true, "a $(describe(x))")
    catch err
        err isa ArgumentError || rethrow()
        "REFUSED the class is declared in a source file: " * sprint(showerror, err)
    end
end

const E = "std::error_code"
case(E, "return by value") do
    e = M.ec_make(5)
    works((e._M_value, e._M_cat != C_NULL), (Cint(5), true), "the value is a field; the category is a pointer")
end
case(E, "pass by value") do
    works(M.ec_value(M.ec_make(5)), 5)
end
case(E, "make") do
    # The category is a pointer to an object of the C++ runtime: taken from a
    # code the library made.
    e = M.setproperties(M.ec_make(0); _M_value = 12)
    M.ec_value(e) == 12 || return "WRONG got $(M.ec_value(e)), the library's answer is 12"
    noway("the category is a pointer only the library can supply; the value of a code the library returned can be changed with setproperties (12 reads back)")
end
done()
