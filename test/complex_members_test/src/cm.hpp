// What test_complex_members_live.jl wraps: structs with std::array and std::complex
// members, and functions that take std::complex, alone and in arrays, views and lists.
#pragma once
#include <array>
#include <complex>
#include <initializer_list>
#include <list>
#include <span>
#include <string>
#include <vector>

namespace cm {

struct Pt { int x; double y; };
enum class Mode : unsigned char { Off = 0, On = 7 };

// Named like std::array and holds one more than it counts: no tuple.
template <class T, std::size_t N> struct array {
    T e[N];
    T extra;
    constexpr const T* data() const { return e; }
    constexpr std::size_t size() const { return N; }
};

struct Frame {
    int id = 1;
    std::array<int, 3> dims{1, 2, 3};
    std::array<double, 2> origin{0.5, 1.5};     // a function takes this type too
    std::array<Pt, 2> pts{Pt{1, 1.5}, Pt{2, 2.5}};
    std::array<Mode, 2> modes{Mode::Off, Mode::On};
    std::array<std::array<short, 2>, 2> grid{{{1, 2}, {3, 4}}};
    const std::array<int, 4> fixed{8, 9, 10, 11};
    std::array<int, 2> two{1, 2};               // `look` has its name in the debug information
    std::complex<double> z{1.0, -2.0};
    std::complex<float> taps[2] = {{1.f, 2.f}, {3.f, 4.f}};
    std::array<std::string, 2> names{"a", "b"};
    array<int, 2> look{{5, 6}, 7};
    array<int, 5> alone{{1, 2, 3, 4, 5}, 6};
    std::vector<std::complex<double>> samples{{1.0, 1.0}, {2.0, 2.0}};
};

Frame* frame();                                   // the library's own
Frame snapshot();
std::string text(const Frame& f, const std::string& member);
double origin_sum(const std::array<double, 2>& a);

// One number.
double abs_value(std::complex<double> z);
double abs_ref(const std::complex<double>& z);
double abs_quiet(std::complex<double> z) noexcept;
float real_f(std::complex<float> z);
void rotate(std::complex<double>& z);             // z *= i
std::complex<double> twice(std::complex<double> z);

// Many.
double sum_im(const std::vector<std::complex<double>>& v);
float sum_im_f(std::vector<std::complex<float>> v);
void conj_all(std::vector<std::complex<double>>& v);   // and appends their sum
std::vector<std::complex<double>> ramp(int n);
int count_all(const std::vector<std::vector<std::complex<double>>>& v);
double span_im(std::span<const std::complex<double>> s);
void span_scale(std::span<std::complex<double>> s, double k);
double list_im(const std::list<std::complex<double>>& v);
double il_im(std::initializer_list<std::complex<double>> v);

// Told apart by what is in them: each answers which it is.
int kind(std::complex<double> z);
int kind(double x);
int width(const std::complex<double>& z);
int width(const std::complex<float>& z);
int which(const std::vector<std::complex<double>>& v);
int which(const std::vector<std::complex<float>>& v);
int which(const std::vector<double>& v);
int where(const std::vector<std::complex<double>>& v);
int where(const std::complex<double>* p);

}  // namespace cm
