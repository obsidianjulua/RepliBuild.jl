#include "cm.hpp"
#include <sstream>

namespace cm {

static Frame g_frame;
Frame* frame() { return &g_frame; }
Frame snapshot() { return g_frame; }
std::string text(const Frame& f, const std::string& m) {
    std::ostringstream o;
    if (m == "dims") o << f.dims[0] << ' ' << f.dims[1] << ' ' << f.dims[2];
    else if (m == "origin") o << f.origin[0] << ' ' << f.origin[1];
    else if (m == "pts") o << f.pts[0].x << ':' << f.pts[0].y << ' ' << f.pts[1].x << ':' << f.pts[1].y;
    else if (m == "modes") o << (int)f.modes[0] << ' ' << (int)f.modes[1];
    else if (m == "grid") o << f.grid[0][0] << f.grid[0][1] << f.grid[1][0] << f.grid[1][1];
    else if (m == "fixed") o << f.fixed[0] << ' ' << f.fixed[1];
    else if (m == "two") o << f.two[0] << ' ' << f.two[1];
    else if (m == "z") o << f.z.real() << ' ' << f.z.imag();
    else if (m == "taps") o << f.taps[0].real() << ' ' << f.taps[0].imag() << ' ' << f.taps[1].real() << ' ' << f.taps[1].imag();
    else if (m == "samples") for (auto& c : f.samples) o << c.real() << ',' << c.imag() << ' ';
    else if (m == "id") o << f.id;
    return o.str();
}
double origin_sum(const std::array<double, 2>& a) { return a[0] + a[1]; }

double abs_value(std::complex<double> z) { return std::abs(z); }
double abs_ref(const std::complex<double>& z) { return std::abs(z); }
double abs_quiet(std::complex<double> z) noexcept { return z.real() * z.real() + z.imag() * z.imag(); }
float real_f(std::complex<float> z) { return z.real() + 10 * z.imag(); }
void rotate(std::complex<double>& z) { z = {-z.imag(), z.real()}; }
std::complex<double> twice(std::complex<double> z) { return 2.0 * z; }

double sum_im(const std::vector<std::complex<double>>& v) { double t = 0; for (auto& z : v) t += z.real() + 100 * z.imag(); return t; }
float sum_im_f(std::vector<std::complex<float>> v) { float t = 0; for (auto& z : v) t += z.real() + 100 * z.imag(); return t; }
void conj_all(std::vector<std::complex<double>>& v) {
    std::complex<double> t{};
    for (auto& z : v) { z = std::conj(z); t += z; }
    v.push_back(t);
}
std::vector<std::complex<double>> ramp(int n) { std::vector<std::complex<double>> v; for (int i = 1; i <= n; i++) v.push_back({(double)i, -(double)i}); return v; }
int count_all(const std::vector<std::vector<std::complex<double>>>& v) { double t = 0; for (auto& r : v) for (auto& z : r) t += z.real() + 10 * z.imag(); return (int)t; }
double span_im(std::span<const std::complex<double>> s) { double t = 0; for (auto& z : s) t += z.real() + 100 * z.imag(); return t; }
void span_scale(std::span<std::complex<double>> s, double k) { for (auto& z : s) z *= k; }
double list_im(const std::list<std::complex<double>>& v) { double t = 0; for (auto& z : v) t += z.real() + 100 * z.imag(); return t; }
double il_im(std::initializer_list<std::complex<double>> v) { double t = 0; for (auto& z : v) t += z.real() + 100 * z.imag(); return t; }

int kind(std::complex<double>) { return 1; }
int kind(double) { return 2; }
int width(const std::complex<double>&) { return 16; }
int width(const std::complex<float>&) { return 8; }
int which(const std::vector<std::complex<double>>&) { return 1; }
int which(const std::vector<std::complex<float>>&) { return 2; }
int which(const std::vector<double>&) { return 3; }
int where(const std::vector<std::complex<double>>&) { return 1; }
int where(const std::complex<double>*) { return 2; }

}  // namespace cm
