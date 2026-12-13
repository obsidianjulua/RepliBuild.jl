#include "records.hpp"
namespace ct {
View<double> make_view(const double* p, long n) { View<double> v; v.data.p = p; v.n = n; return v; }
long view_size(View<double> v) { return v.n; }
double view_first(View<double> v) { return v.data.p[0]; }
View<double> view_advance(View<double> v, long k) { v.data.p += k; v.n -= k; return v; }

Tagged<double> make_tagged(double h, double t) { return Tagged<double>{{h}, t}; }
double tagged_diff(Tagged<double> x) { return x.h - x.t; }
Tagged<double> tagged_swap(Tagged<double> x) { return Tagged<double>{{x.t}, x.h}; }

Mixed make_mixed(float a, float b, int k) { return Mixed{{a, b}, k}; }
double mixed_sum(Mixed m) { return double(m.f.a) + double(m.f.b) + m.k; }
Mixed mixed_bump(Mixed m, int by) { return Mixed{{m.f.a + by, m.f.b - by}, m.k * by}; }
}
