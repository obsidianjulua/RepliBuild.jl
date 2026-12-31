// A std::array whose element is a class that hands out parts of itself with
// `[0]`: it looks like a fixed array to one question and is none, since it has
// no size(). Most vector-math classes are like this (glm::vec has length()).
#pragma once
#include <array>
#include <vector>

namespace aoc {

// The plain struct beside it, which was always a tuple's element.
struct Plain { float x, y; };

// Indexable, and says its length some other way than size().
struct Vec {
    float x, y;
    static constexpr int length() { return 2; }
    constexpr const float& operator[](int i) const { return i == 0 ? x : y; }
    constexpr float& operator[](int i) { return i == 0 ? x : y; }
};

// Its `[0]` is a class again (a matrix of columns).
struct Mat {
    Vec c[2];
    constexpr const Vec& operator[](int i) const { return c[i]; }
};

// Elements by data(), and a size() that is no count.
struct Named {
    int v[3];
    constexpr const int* data() const { return v; }
    void size(int) const {}
};

// `T()` is well formed and `T{}` is not (the member's constructor is explicit),
// so a question that makes a `T{}` cannot be asked of it.
struct Tag { explicit Tag() = default; };
struct Odd {
    float v;
    Tag tag;
    const float& operator[](int) const { return v; }
};

// Has both `[0]` and size(): a fixed array itself.
struct Pair {
    int v[2];
    constexpr const int& operator[](int i) const { return v[i]; }
    constexpr std::size_t size() const { return 2; }
};

std::array<Plain, 3> plain(float x);
float plain_sum(const std::array<Plain, 3>& a);

std::array<Vec, 3> vecs(float x);
const std::array<Vec, 3>& kept();
float vec_sum(const std::array<Vec, 3>& a);
float vec_sum_value(std::array<Vec, 3> a);
void vec_scale(std::array<Vec, 3>& a, float by);

std::array<Mat, 2> mats(float x);
float mat_sum(const std::array<Mat, 2>& a);

std::array<Named, 2> named(int x);
int named_sum(const std::array<Named, 2>& a);

std::array<Odd, 2> odd(float x);
float odd_sum(const std::array<Odd, 2>& a);

std::array<Pair, 2> pairs(int x);
int pair_sum(const std::array<Pair, 2>& a);

std::vector<std::array<Vec, 2>> segments(int n);
float segments_sum(const std::vector<std::array<Vec, 2>>& s);

}  // namespace aoc
