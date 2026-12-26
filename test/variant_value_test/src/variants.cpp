#include "variants.h"

namespace vv {

ID  make_id(int w)  { if (w == 0) return -7; return 2.5; }
FD  make_fd(int w)  { if (w == 0) return 1.5f; return -2.25; }
IFC make_ifc(int w) { if (w == 0) return -7; if (w == 1) return 0.5f; return 'z'; }
BC  make_bc(int w)  { if (w == 0) return true; return 'q'; }
PI  make_pi(int w)  { if (w == 0) return Point{1.5, -2.5}; return 77; }
DI  make_di(int w)  { if (w == 0) return Dot{1.5f, -2.5f}; return 77; }
MI  make_mi(int w)  { if (w == 0) return std::monostate{}; return 41; }
ME  make_me(int w)  { if (w == 0) return Mode::on; return 123456789012L; }

// 1000 times the alternative, and the value.
double take_id(ID v)   { return 1000.0 * v.index() + (v.index() == 0 ? std::get<0>(v) : std::get<1>(v)); }
double take_fd(FD v)   { return 1000.0 * v.index() + (v.index() == 0 ? std::get<0>(v) : std::get<1>(v)); }
double take_ifc(IFC v) {
    return 1000.0 * v.index() + (v.index() == 0 ? (double)std::get<0>(v) : v.index() == 1 ? std::get<1>(v) : std::get<2>(v));
}
double take_bc(BC v) { return 1000.0 * v.index() + (v.index() == 0 ? (int)std::get<0>(v) : (int)std::get<1>(v)); }
double take_pi(PI v) { return 1000.0 * v.index() + (v.index() == 0 ? std::get<0>(v).x * 10 + std::get<0>(v).y : std::get<1>(v)); }
double take_di(DI v) { return 1000.0 * v.index() + (v.index() == 0 ? std::get<0>(v).x * 10 + std::get<0>(v).y : std::get<1>(v)); }
double take_mi(MI v) { return 1000.0 * v.index() + (v.index() == 0 ? 0 : std::get<1>(v)); }
double take_me(ME v) { return 1000.0 * v.index() + (v.index() == 0 ? (int)std::get<0>(v) : (double)std::get<1>(v)); }

double id_after_five(int a, int b, int c, int d, int e, ID v, int after) {
    return take_id(v) + 10000.0 * (a + 2 * b + 3 * c + 4 * d + 5 * e) + 1e7 * after;
}
double id_and_fd(ID a, double between, FD b, int last) { return take_id(a) + 1e4 * between + 1e6 * take_fd(b) + 1e11 * last; }
double id_twice(ID a, ID b) noexcept { return take_id(a) + 1e6 * take_id(b); }
ID     id_pass(ID v) noexcept { return v; }

ID  Meter::read() const noexcept { return last; }
int Meter::set(ID v) { last = v; return (int)v.index(); }

Cell   make_cell(int w, int tag) { return Cell{make_id(w), tag}; }
double take_cell(Cell c) { return take_id(c.v) + 1e6 * c.tag; }
Marked make_marked(int x) { return Marked{x, {}}; }
int    take_marked(Marked m) { return m.x + 1; }

std::optional<ID> maybe_id(int w) { if (w < 0) return std::nullopt; return make_id(w); }

int  sum3(std::span<const int, 3> s) { return s[0] * 100 + s[1] * 10 + s[2]; }
int  sum3_after(int a, std::span<const int, 3> s, int b) { return sum3(s) * a + b; }
void fill2(std::span<double, 2> s, double x) { s[0] = x; s[1] = -x; }
static const int kTable[3] = {4, 5, 6};
std::span<const int, 3> table3() { return std::span<const int, 3>(kTable); }

long long                 seconds_of(std::chrono::seconds s) { return s.count() + 1; }
std::chrono::milliseconds to_ms(std::chrono::seconds s) { return s; }
std::pair<int, std::monostate> with_nothing(int x) { return {x, {}}; }
int                            take_nothing(std::pair<int, std::monostate> p) { return p.first * 2; }

#ifdef __cpp_lib_expected
std::expected<int, double> half_of(int x) { if (x % 2) return std::unexpected(x / 2.0); return x / 2; }
double                     take_expected(std::expected<int, double> e) { return e ? 1000.0 + *e : e.error(); }
#endif

}  // namespace vv
