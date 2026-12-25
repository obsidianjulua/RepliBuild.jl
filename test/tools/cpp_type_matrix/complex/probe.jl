include(joinpath(@__DIR__, "probe_support.jl"))
const M = load_wrapper()

const C = "std::complex<double>"
case(C, "make") do
    works(M.cx_abs(M.complex_double(3.0 + 4.0im)), 5.0, "the struct, from a ComplexF64")
end
case(C, "takes a Julia Complex") do
    takes(5.0, "a ComplexF64") do
        M.cx_abs(3.0 + 4.0im)
    end
end
case(C, "pass by value") do
    works(M.cx_abs(M.cx_make(3.0, 4.0)), 5.0)
end
case(C, "pass by reference") do
    works(M.cx_abs_ref(Ref(M.complex_double(3.0 + 4.0im))), 5.0)
end
case(C, "return by value") do
    works(M.cx_make(3.0, 4.0)._M_value, 3.0 + 4.0im, "a ComplexF64 in the field `_M_value`")
end

case(C, "a double parameter takes an Integer") do
    takes(5.0, "an Int where C++ takes a double") do
        M.cx_abs(M.cx_make(3, 4))
    end
end

const F = "std::complex<float>"
case(F, "make") do
    works(M.cxf_re(M.complex_float(1.5f0 + 2.0f0im)), 1.5f0)
end
case(F, "return by value") do
    works(M.cxf_make(1.5f0, 2.0f0)._M_value, 1.5f0 + 2.0f0im)
end
const CV = "std::vector<std::complex<double>>"
case(CV, "takes a Julia Vector") do
    takes(4.0, "a Vector{ComplexF64}") do
        M.cxv_sum_re([1.0 + 2.0im, 3.0 + 0.0im])
    end
end
case(CV, "pass by reference") do
    works(M.cxv_sum_re([M.complex_double(1.0 + 2.0im), M.complex_double(3.0 + 0.0im)]), 4.0, "a Vector of the wrapper's struct")
end
case(CV, "return by value") do
    v = M.cxv_make(3)
    works([z._M_value for z in v], [1.0 - 1.0im, 2.0 - 2.0im, 3.0 - 3.0im], "a $(describe(v)); each number in the struct's field `_M_value`")
end
done()
