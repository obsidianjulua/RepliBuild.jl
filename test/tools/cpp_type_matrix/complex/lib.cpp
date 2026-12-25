#include <complex>
#include <vector>
std::complex<double> cx_make(double re, double im) { return {re, im}; }
double cx_abs(std::complex<double> z) { return std::abs(z); }
double cx_abs_ref(const std::complex<double>& z) { return std::abs(z); }
std::complex<float> cxf_make(float re, float im) { return {re, im}; }
float cxf_re(std::complex<float> z) { return z.real(); }
double cxv_sum_re(const std::vector<std::complex<double>>& v) { double t = 0; for (auto& z : v) t += z.real(); return t; }
std::vector<std::complex<double>> cxv_make(int n) { std::vector<std::complex<double>> v; for (int i = 1; i <= n; i++) v.push_back({(double)i, -(double)i}); return v; }
