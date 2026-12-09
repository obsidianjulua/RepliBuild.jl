#include "stdarray.hpp"

namespace sa {

double sum2(std::array<double, 2> a) { return a[0] + a[1]; }
long long isum4(const std::array<int, 4>& a) { return (long long)a[0] + a[1] + a[2] + a[3]; }
void fill4(std::array<int, 4>& a, int v) {
    for (std::size_t i = 0; i < a.size(); ++i) a[i] = v + (int)i;
}
std::array<double, 2> origin() { return {1.5, 2.5}; }
static const std::array<std::array<double, 3>, 3> kIdentity = {{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};
const std::array<double, 3>& basis(int i) { return kIdentity[(std::size_t)i % 3]; }
long long bytes_sum(const std::array<std::uint8_t, 4>& b) { return (long long)b[0] + b[1] + b[2] + b[3]; }

double vsum(const std::vector<std::array<double, 2> >& v) {
    double s = 0;
    for (const auto& p : v) s += p[0] + p[1];
    return s;
}
std::size_t vcount(std::vector<std::array<double, 2> > v) { return v.size(); }
void vscale(std::vector<std::array<double, 2> >& v, double k) {
    for (auto& p : v) { p[0] *= k; p[1] *= k; }
    v.push_back({k, -k});
}
std::vector<std::array<double, 2> > square(double s) { return {{0, 0}, {s, 0}, {s, s}, {0, s}}; }
const std::vector<std::array<double, 2> >& kept() {
    static const std::vector<std::array<double, 2> > k = {{1, 2}, {3, 4}, {5, 6}};
    return k;
}

double rings_sum(const std::vector<std::vector<std::array<double, 2> > >& r) {
    double s = 0;
    for (const auto& ring : r) s += vsum(ring);
    return s;
}
std::size_t rings_points(const std::vector<std::vector<std::array<double, 2> > >& r) {
    std::size_t n = 0;
    for (const auto& ring : r) n += ring.size();
    return n;
}
void rings_push(std::vector<std::vector<std::array<double, 2> > >& r, double s) { r.push_back({{s, s}}); }
std::vector<std::vector<std::array<double, 2> > > grid(int n) {
    std::vector<std::vector<std::array<double, 2> > > g;
    for (int i = 0; i < n; ++i) {
        std::vector<std::array<double, 2> > ring;
        for (int j = 0; j <= i; ++j) ring.push_back({(double)i, (double)j});
        g.push_back(ring);
    }
    return g;
}

double trace3(const std::array<std::array<double, 3>, 3>& m) { return m[0][0] + m[1][1] + m[2][2]; }
std::array<std::array<double, 3>, 3> identity3() { return kIdentity; }
double vtrace(const std::vector<std::array<std::array<double, 3>, 3> >& ms) {
    double s = 0;
    for (const auto& m : ms) s += trace3(m);
    return s;
}

int colors_code(const std::array<Color, 3>& c) { return (int)c[0] * 100 + (int)c[1] * 10 + (int)c[2]; }
int vcolors(const std::vector<std::array<Color, 2> >& v) {
    int s = 0;
    for (const auto& c : v) s += (int)c[0] + (int)c[1];
    return s;
}
double pts_sum(const std::array<Pt, 2>& p) { return p[0].x + p[0].y + p[1].x + p[1].y; }
double vpts(const std::vector<std::array<Pt, 2> >& v) {
    double s = 0;
    for (const auto& p : v) s += pts_sum(p);
    return s;
}
int bools(const std::array<bool, 4>& b) { return (int)b[0] + b[1] + b[2] + b[3]; }
int vbools(const std::vector<std::array<bool, 3> >& v) {
    int s = 0;
    for (const auto& b : v) s += (int)b[0] + b[1] + b[2];
    return s;
}
std::vector<std::array<bool, 3> > bool_rows(int n) {
    std::vector<std::array<bool, 3> > o;
    for (int i = 0; i < n; ++i) o.push_back({i % 2 == 1, true, false});
    return o;
}

int pick(const std::array<int, 2>&) { return 1; }
int pick(const std::array<double, 2>&) { return 2; }

double tri_sum(const Tri& t) { return t.w[0] + t.w[1] + t.w[2] + t.id; }
Tri tri_make(double a) { return Tri{{a, 2 * a, 3 * a}, 7}; }

double lookalike(const std::vector<sa::array<double, 2> >& v) {
    double s = 0;
    for (const auto& a : v) s += a.e[0] + a.e[1] + a.extra;
    return s;
}

}  // namespace sa
