#include "views.hpp"
#include <stdexcept>

namespace ev {

template <class S> static long total(const S& s) { long t = 0; for (std::size_t i = 0; i < s.size(); ++i) t += s.data()[i]; return t; }

long sum(std::span<const int> v) noexcept { return total(v); }
long sum_ref(const std::span<const int>& v) { return total(v); }
long sum_moved(std::span<const int>&& v) { return total(v); }
double mean(std::span<const double> v) { double t = 0; for (double x : v) t += x; return v.empty() ? 0 : t / double(v.size()); }
void scale(std::span<double> v, double by) { for (double& x : v) x *= by; }
double area(std::span<const Pt> v) {
    double t = 0;
    for (std::size_t i = 0; i < v.size(); ++i) { const Pt& a = v[i]; const Pt& b = v[(i + 1) % v.size()]; t += a.x * b.y - b.x * a.y; }
    return t / 2;
}
int reds(std::span<const Color> v) { int n = 0; for (Color c : v) n += c == Color::Red; return n; }
long dot4(const std::span<const int, 4>& v) { return long(v[0]) * v[2] + long(v[1]) * v[3]; }
std::uintptr_t where(std::span<const int> v) { return reinterpret_cast<std::uintptr_t>(v.data()); }
int bytes_sum(std::span<const std::uint8_t> v) { int t = 0; for (auto b : v) t += b; return t; }
int letters(std::span<const char> v) { int n = 0; for (char c : v) n += c >= 'a' && c <= 'z'; return n; }
void checked(std::span<int> v, int limit) {
    for (int& x : v) { if (x > limit) throw std::out_of_range("past the limit"); x = -x; }
}

long slice_sum(Slice<const long> v) { return total(v); }
void slice_fill(const Slice<int>& v, int x) { for (int& e : v) e = x; }
int upper(Slice<char> t) { int n = 0; for (char& c : t) if (c >= 'a' && c <= 'z') { c = char(c - 32); ++n; } return n; }

Owner::Owner(const int* p, std::size_t n) : p_(new int[n]), n_(n) { for (std::size_t i = 0; i < n; ++i) p_[i] = p[i]; }
Owner::Owner(const Owner& o) : Owner(o.p_, o.n_) {}
Owner::~Owner() { delete[] p_; }
long owner_sum(const Owner& o) { return total(o); }
long inline_sum(const Inline4& v) { return total(v); }

std::size_t text_length(TextSlice t) { return t.size(); }
std::size_t view_length(std::string_view t) { return t.size(); }

static int g_table[] = {2, 3, 5, 7, 11};
static const Pt g_corners[] = {{0, 0}, {1, 0}, {1, 2}};
static int g_evens[] = {2, 4};
std::span<const int> table() { return g_table; }
Slice<const Pt> corners() { return Slice<const Pt>(g_corners, 3); }
Slice<int> nothing() { return Slice<int>(); }
std::span<const std::string> names() { static const std::vector<std::string> n{"one", "a name longer than a short string holds"}; return n; }
std::span<const int> evens() { return g_evens; }
int evens_struct() { return 77; }

long Store::total() const { return ev::total(v_); }
Store& store() { static Store s; return s; }

int beside_vector(std::span<const int>) { return 1; }
int beside_vector(const std::vector<int>&) { return 2; }
int beside_pointer(std::span<const int>) { return 1; }
int beside_pointer(const int*) { return 2; }
int beside_list(std::span<const int>) { return 1; }
int beside_list(std::initializer_list<int>) { return 2; }
int by_element(std::span<const int> v) { return 100 + int(v.size()); }
int by_element(std::span<const double> v) { return 200 + int(v.size()); }
int beside_scalar(std::span<const int> v) { return 100 + int(v.size()); }
int beside_scalar(int v) { return v; }

}  // namespace ev
