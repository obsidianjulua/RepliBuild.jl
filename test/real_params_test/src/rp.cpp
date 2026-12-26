#include "rp.hpp"
#include <cstdarg>
double Slab::area() const { return w_ * h_; }
double Slab::grow(double by) { w_ += by; return w_; }
double Slab::grow(int times) { w_ += 1000 * times; return w_; }
double Slab::tilt(float angle) { return (double)angle; }
Slab* make_slab(double w, float h) { return new Slab(w, h); }

namespace rp {
double half(double x) noexcept { return x / 2; }
double halff(float x) noexcept { return (double)x; }
double mixed(double a, float b, int c) { return a * 100 + (double)b * 10 + c; }
double sum8(float a, double b, float c, double d, float e, double f, float g, double h) {
    return a + 2 * b + 4 * c + 8 * d + 16 * e + 32 * f + 64 * g + 128 * h;
}
int beside_int(int) { return 1; }
int beside_int(double) { return 2; }
int beside_intf(int) noexcept { return 1; }
int beside_intf(float) noexcept { return 2; }
int beside_float(float) { return 1; }
int beside_float(double) { return 2; }
int beside_bool(bool) { return 1; }
int beside_bool(double) { return 2; }
int beside_text(const char*) { return 1; }
int beside_text(double) { return 2; }
int beside_string(const std::string&) { return 1; }
int beside_string(double) { return 2; }
int beside_enum(Mode m) { return 100 + (int)m; }
int beside_enum(double) { return 2; }
int beside_optional(std::optional<double> x) { return x ? 1 : 0; }
int beside_optional(double) { return 2; }
int beside_variant(const std::variant<int, double>& x) { return 10 + (int)x.index(); }
int beside_variant(double) { return 2; }
int beside_vector(const std::vector<double>& x) { return 10 + (int)x.size(); }
int beside_vector(double) { return 2; }
int beside_complex(const std::complex<double>&) { return 1; }
int beside_complex(double) { return 2; }
std::complex<double> make_complex(double re, double im) { return std::complex<double>(re, im); }
int beside_function(std::function<double(double)> f) { return 10 + (int)f(1.0); }
int beside_function(double) { return 2; }
int two(int, const char*) { return 1; }
int two(double, const std::string&) { return 2; }

Dial::Dial(double at, float step) : at_(at), step_(step), name_("a dial with a name that is not short") {}
Dial::~Dial() {}
double Dial::at() const { return at_; }
double Dial::turn(double by) { return at_ += by; }
double Dial::turn(int clicks) { return at_ += clicks * step_ + 1000; }
int Dial::which() const { return 1; }
int Dial::which(double) { return 2; }

double add_all(double first, int n, ...) {
    va_list ap;
    va_start(ap, n);
    for (int i = 0; i < n; ++i) first += va_arg(ap, double);
    va_end(ap);
    return first;
}
// Uses, so that the debug information describes what only a caller would name.
double use_all() {
    Dial d(1.0);
    Slab s(1, 2);
    return d.at() + s.area() + s.grow(1) + s.grow(1.0) + s.tilt(1.0f);
}
}
