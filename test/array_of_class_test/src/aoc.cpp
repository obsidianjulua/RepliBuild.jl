#include "aoc.hpp"

namespace aoc {

// Each value has a weight of its own, so a swapped or shifted one shows.
template <class A> static float weigh(const A& a) {
    float s = 0; int k = 1;
    for (const auto& p : a) { s += k++ * p.x; s += k++ * p.y; }
    return s;
}

std::array<Plain, 3> plain(float x) { return {Plain{x, x + 1}, Plain{x + 2, x + 3}, Plain{x + 4, x + 5}}; }
float plain_sum(const std::array<Plain, 3>& a) { return weigh(a); }

static std::array<Vec, 3> held = {Vec{10, 20}, Vec{30, 40}, Vec{50, 60}};
std::array<Vec, 3> vecs(float x) { return {Vec{x, x + 1}, Vec{x + 2, x + 3}, Vec{x + 4, x + 5}}; }
const std::array<Vec, 3>& kept() { return held; }
float vec_sum(const std::array<Vec, 3>& a) { return weigh(a); }
float vec_sum_value(std::array<Vec, 3> a) { return weigh(a); }
void vec_scale(std::array<Vec, 3>& a, float by) { for (auto& v : a) { v[0] *= by; v[1] *= by; } }

std::array<Mat, 2> mats(float x) {
    return {Mat{{Vec{x, x + 1}, Vec{x + 2, x + 3}}}, Mat{{Vec{x + 4, x + 5}, Vec{x + 6, x + 7}}}};
}
float mat_sum(const std::array<Mat, 2>& a) {
    float s = 0; int k = 1;
    for (const auto& m : a) for (int c = 0; c < 2; c++) for (int r = 0; r < 2; r++) s += k++ * m[c][r];
    return s;
}

std::array<Named, 2> named(int x) { return {Named{{x, x + 1, x + 2}}, Named{{x + 3, x + 4, x + 5}}}; }
int named_sum(const std::array<Named, 2>& a) {
    int s = 0, k = 1;
    for (const auto& n : a) for (int i = 0; i < 3; i++) s += k++ * n.data()[i];
    return s;
}

std::array<Odd, 2> odd(float x) {
    std::array<Odd, 2> a = {Odd{x, Tag()}, Odd{x + 1, Tag()}};
    return a;
}
float odd_sum(const std::array<Odd, 2>& a) { return a[0].v + 2 * a[1].v; }

std::array<Pair, 2> pairs(int x) { return {Pair{{x, x + 1}}, Pair{{x + 2, x + 3}}}; }
int pair_sum(const std::array<Pair, 2>& a) { return a[0][0] + 2 * a[0][1] + 3 * a[1][0] + 4 * a[1][1]; }

std::vector<std::array<Vec, 2>> segments(int n) {
    std::vector<std::array<Vec, 2>> s;
    for (int i = 0; i < n; i++) s.push_back({Vec{float(i), float(i + 1)}, Vec{float(i + 2), float(i + 3)}});
    return s;
}
float segments_sum(const std::vector<std::array<Vec, 2>>& s) { float t = 0; for (const auto& a : s) t += weigh(a); return t; }

// Its element is declared in no header, so the build cannot ask its compiler
// about the array: the wrap says so instead of leaving the struct unexplained.
struct Hidden { int a, b; };
std::array<Hidden, 2> hidden(int x) { return {Hidden{x, x + 1}, Hidden{x + 2, x + 3}}; }

}  // namespace aoc
